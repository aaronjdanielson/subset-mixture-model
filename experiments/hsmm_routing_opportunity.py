"""How much room is there to improve the routing of kernel cells? Exploratory, not part of
paper/hsmm_paper.tex.

For a fitted H-SMM-K (the paper's fit, paired selection rule), the mass that a cell borrows is
sent to its drop-one parents in proportion to the precision weights. With r_s the share of the
root in the distribution of cell s and G_s the distribution of its non-root part, the recursion
H_s = (1 - lam_s) K_s + lam_s sum_p w_sp H_p factors as

    H_s = r_s F_0 + (1 - lam_s) K_s + (lam_s - r_s) sum_p q_sp G_p,
    q_sp = w_sp (1 - r_p) / sum_v w_sv (1 - r_v),

so the routing q among the parents can be changed while every cell keeps its root share and
the mass it retains on its own kernels. Policies, all with the fitted mixture weights,
bandwidth, borrowing fractions, and root share of every forecast:

  original     q as fitted (reproduces H-SMM-K; checked against KernelHSMM.score)
  protect j    q restricted to the parents that keep feature j, where such a parent exists
               (otherwise the original q), renormalized
  uniform      q proportional to 1 - r_p (equal parent weights)
  equal-root   the control of experiments/hsmm_root_controls.py: no intermediate borrowing

For every validation and test input the script stores the CRPS of every policy and the
integrated squared differences between their distribution functions; with these, the CRPS
of any convex combination of the policies is b'L - b'Db/2 per input. The analysis fits the
combination on the validation set (one weight vector, or one per support stratum) and scores
it on the test set, and reports the best policy chosen per test input after the fact as an
upper bound for this library of policies.

Usage
  python -I experiments/hsmm_routing_opportunity.py run [--workers 5]
  python -I experiments/hsmm_routing_opportunity.py analyze
"""
import sys
import time
import pathlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "results" / "tables" / "routing_opportunity"
DATASETS = ["nba", "ames_housing"]
SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]


def policies(features):
    return ["original"] + [f"protect {f}" for f in features] + ["uniform", "equal-root"]


def route(m, st, rec, pm, policy, protect=None):
    """Weight per pattern [r, P2] and root share [r] under a routing policy (see above)."""
    from smm.scalable import subset_sum
    if policy == "equal-root":
        return m._B_root_matched(st, rec, pm)
    lat = m.lat
    N = st["N"]; r = N.shape[0]; P2 = lat.P2
    obs = N > 0
    obs[:, 0] = False
    w = np.where(obs, pm[None, :], 0.0)
    z = w.sum(axis=1, keepdims=True)
    any_obs = z[:, 0] > 0
    start = np.where(any_obs[:, None], w / np.where(z > 0, z, 1.0), 0.0)
    lam = rec["lam"]
    R = np.where(obs, np.nan_to_num(rec["R"]), 0.0)
    share = (start * R).sum(1) + (~any_obs)
    g = start * (1.0 - R)                                    # non-root mass at each cell
    kept = np.zeros((r, P2))
    rowoff = np.arange(r)[:, None, None] * P2
    for k, masks, _ in reversed(lat.levels):
        P, wk = rec["omega"][k]                              # parents [nm, k], weights [r, nm, k]
        ok = obs[:, masks]
        Rs, lt = R[:, masks], lam[:, masks]
        den = np.where(ok & (1.0 - Rs > 0), 1.0 - Rs, np.inf)
        gs = np.where(ok, g[:, masks], 0.0)
        kept[:, masks] += gs * (1.0 - lt) / den
        if k == 1:                                           # the parent is the root
            continue
        move = gs * (lt - Rs) / den
        q = wk * (1.0 - R[:, P])
        if policy == "uniform":
            q = np.broadcast_to(1.0 - R[:, P], q.shape).copy()
        elif policy == "protect":
            bit = 1 << protect
            drops = (masks[:, None] & bit).astype(bool) & ~(P & bit).astype(bool)   # [nm, k]
            qk = np.where(drops[None, :, :], 0.0, q)
            has = qk.sum(2, keepdims=True) > 0
            q = np.where(has, qk, q)
        qs = q.sum(2, keepdims=True)
        q = np.where(qs > 0, q / np.where(qs > 0, qs, 1.0), 0.0)
        idx = (rowoff + P[None, :, :]).ravel()
        g += np.bincount(idx, weights=(move[:, :, None] * q).ravel(),
                         minlength=r * P2).reshape(r, P2)
    own = np.where(obs, kept / np.where(obs, N, 1.0), 0.0)
    return subset_sum(own, lat.D), share


def policy_scores(m, df, features, T=2048):
    """Per input: CRPS of every policy [m, K] and the integrated squared differences of their
    distribution functions on the outcome-free grid [m, K, K]."""
    from scipy.stats import t as student_t
    from smm.scalable import (_blocks, crps_on_grid, kernel_root_tail, outcome_free_grid)
    Xq = m._codes(df); y = df[m.target].to_numpy(float)
    h, g, ytr, pairs = m.h_, m.gamma_, m.ytr_, m.pairs_
    grid = outcome_free_grid(ytr, h, T)
    Phi = m._Phi(grid, h)
    pm = m._pi_mask(m.pi_)
    wq = np.r_[np.diff(grid) / 2, 0.0] + np.r_[0.0, np.diff(grid) / 2]   # trapezoid weights
    names = policies(features)
    K = len(names)
    crps = np.empty((len(y), K)); dist = np.empty((len(y), K, K)); root = np.empty(len(y))
    for sl in _blocks(len(y), 256):
        code = pairs.codes(Xq[sl]); yb = y[sl]
        st = pairs.stats(Xq[sl], yb, [h], raw=("SY", "H"), code=code)
        rec = m._recursion(st, h, g, yb, st["H"][0], mult=m.kmult_, want_R=True)
        loc, sc2, nu = m._root_student(st["N"][:, 0], st["SY"][:, 0], st["SY2"][:, 0])
        sd = np.sqrt(sc2)
        Rcdf = student_t.cdf(grid[None, :], nu, loc[:, None], sd[:, None])
        F = np.empty((len(yb), K, len(grid)))
        for j, name in enumerate(names):
            pol, prot = ("protect", features.index(name[8:])) if name.startswith("protect ") \
                else (name, None)
            B, r = route(m, st, rec, pm, pol, prot)
            A = np.take_along_axis(B, code.astype(np.int64), axis=1)
            F[:, j] = A @ Phi + r[:, None] * Rcdf
            tail = kernel_root_tail(A.sum(1), grid, r, loc, sd, nu)
            crps[sl, j] = crps_on_grid(F[:, j], grid, yb, tail, sd)
            if j == 0:
                root[sl] = r
            else:
                assert np.allclose(r, root[sl], atol=1e-10), name    # the root share is fixed
        G = np.einsum("bjt,bkt->bjk", F * wq, F)               # integrals of F_j F_k
        dg = np.einsum("bjj->bj", G)
        dist[sl] = np.maximum(dg[:, :, None] + dg[:, None, :] - 2 * G, 0.0)
    return crps, dist, root


def job(name, seed):
    import experiments.ompfix  # noqa: F401
    import torch
    from experiments import datasets as D
    from experiments.hsmm_root_controls import strata
    from smm.scalable import KernelHSMM
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    m = KernelHSMM(cat, tgt, hierarchical=True, seed=seed, threads=1).fit(tr, va)
    m.use("paired")
    out = {}
    for split, df in (("val", va), ("test", te)):
        crps, dist, root = policy_scores(m, df, cat)
        if split == "test":                                  # the original policy is H-SMM-K
            ref = m.score(df)[1]["crps"]
            assert np.allclose(crps[:, 0], ref, rtol=1e-9, atol=1e-12), \
                np.max(np.abs(crps[:, 0] / ref - 1))
            ctl = m.score(df, variant="root_matched")[1]["crps"]
            assert np.allclose(crps[:, -1], ctl, rtol=1e-9, atol=1e-12)
        n_full, unseen = strata(tr, df, cat)
        out[split] = dict(crps=crps, dist=dist, root=root, n_full=n_full, unseen=unseen,
                          y=df[tgt].to_numpy(float))
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{name}_s{seed}.npz", names=np.array(policies(cat)),
                        **{f"{s}_{k}": v for s, d in out.items() for k, v in d.items()})
    return name, seed, time.perf_counter() - t0


def run(workers):
    todo = [(d, s) for d in DATASETS for s in SEEDS if not (OUT / f"{d}_s{s}.npz").exists()]
    print(len(todo), "jobs", flush=True)
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                             max_tasks_per_child=1) as ex:
        futs = {ex.submit(job, *t): t for t in todo}
        for f in as_completed(futs):
            try:
                n, s, dt = f.result()
                print(f"{n} seed={s} ({dt:.0f}s)", flush=True)
            except Exception as e:
                print("FAILED", futs[f], repr(e), flush=True)


def simplex_fit(L, Dm):
    """argmin over the simplex of b'L - b'Db/2 (convex: D is a matrix of squared distances
    between distribution functions, conditionally negative definite)."""
    from scipy.optimize import minimize
    K = len(L)
    b0 = np.eye(K)[0]
    res = minimize(lambda b: (b @ L - 0.5 * b @ Dm @ b, L - Dm @ b), b0, jac=True,
                   method="SLSQP", bounds=[(0, 1)] * K,
                   constraints={"type": "eq", "fun": lambda b: b.sum() - 1,
                                "jac": lambda b: np.ones(K)},
                   options={"ftol": 1e-14, "maxiter": 1000})
    b = np.maximum(res.x, 0)
    return b / b.sum()


def mix_crps(crps, dist, b):
    """Per-input CRPS of the combination with weights b [K] or [m, K]."""
    b = np.broadcast_to(b, crps.shape)
    return (b * crps).sum(1) - 0.5 * np.einsum("ij,ijk,ik->i", b, dist, b)


def stratum(n_full, unseen):
    return np.select([(n_full == 0) & unseen, n_full == 0, n_full <= 2], ["new", "absent", "few"],
                     "many")


def analyze():
    rows, weights = [], []
    for name in DATASETS:
        for seed in SEEDS:
            p = OUT / f"{name}_s{seed}.npz"
            if not p.exists():
                continue
            z = np.load(p, allow_pickle=False)
            names = list(z["names"])
            V = {k: z[f"val_{k}"] for k in ("crps", "dist", "n_full", "unseen")}
            T = {k: z[f"test_{k}"] for k in ("crps", "dist", "n_full", "unseen")}
            sv, stt = stratum(V["n_full"], V["unseen"]), stratum(T["n_full"], T["unseen"])
            base = T["crps"][:, 0].mean()
            res = {f"single: {n}": T["crps"][:, j].mean() for j, n in enumerate(names)}
            bg = simplex_fit(V["crps"].mean(0), V["dist"].mean(0))
            res["global mixture"] = mix_crps(T["crps"], T["dist"], bg).mean()
            bs = np.tile(bg, (len(stt), 1))
            for s in np.unique(stt):
                mv = sv == s
                if mv.sum() >= 30:
                    bs[stt == s] = simplex_fit(V["crps"][mv].mean(0), V["dist"][mv].mean(0))
            res["mixture by stratum"] = mix_crps(T["crps"], T["dist"], bs).mean()
            res["oracle policy per input"] = T["crps"].min(1).mean()
            bo = simplex_fit(T["crps"].mean(0), T["dist"].mean(0))
            res["global mixture fitted on test"] = mix_crps(T["crps"], T["dist"], bo).mean()
            for k, v in res.items():
                rows.append(dict(dataset=name, seed=seed, method=k, crps=v,
                                 rel=100 * (v / base - 1)))
            weights.append(dict(dataset=name, seed=seed,
                                **{n: round(float(b), 3) for n, b in zip(names, bg)}))
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    s = d.groupby(["dataset", "method"], sort=False).agg(
        crps=("crps", "mean"), rel=("rel", "mean"), lo=("rel", "min"), hi=("rel", "max"),
        better=("rel", lambda x: int((x < 0).sum())))
    print(s.round(3).to_string())
    print(pd.DataFrame(weights).groupby("dataset").mean().drop(columns="seed").round(3).T.to_string())
    OUT.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT / "analysis.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 5)
    else:
        analyze()
