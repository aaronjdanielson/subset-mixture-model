"""
Count saturation and free per-pattern weights for the categorical kernel estimator,
checked against H-SMM-K on NBA attendance. Exploratory; not used in the paper.

A training row i agrees with an input x on a set P of features, its match pattern, and
the product kernel gives it weight w_P = prod_{j not in P} lambda_j. Write N_P(x) for
the number of training rows with pattern P and Fbar_P(t | x) for the mean of
Phi((t - y_i) / h) over them. Every variant forecasts

    F(t | x) = sum_P g_P Fbar_P(t | x) / sum_P g_P     (patterns with N_P(x) > 0)

with group weight
    LR        g_P = w_P N_P                          Li-Racine (count-proportional)
    LR+free   g_P = w_P N_P exp(beta_P)
    LR+sat    g_P = w_P N_P / (N_P + kappa)
    PatSat    g_P = w_P N_P / (N_P + kappa) exp(beta_P)

kappa -> infinity recovers LR; kappa -> 0 gives an observed pattern group the weight
w_P exp(beta_P) whatever its size. beta has one entry per pattern (2^D) and a ridge
penalty toward 0, the product form.

Tuning follows experiments/kernel_baseline.LiRacineCRPS: training rows form the groups,
validation rows choose the parameters. For each h in kernel_baseline.H_MULT the
parameters minimize the mean validation CRPS (analytic gradients, L-BFGS-B, starts at
the least-squares cross-validated lambda and at lambda = 0.05 and 0.3), and h is chosen
by the paired one-standard-error rule. The ridge weight is chosen by two-fold
cross-validation within the validation rows, at the h chosen for the variant without
beta; the beta variants start from that variant's optimum at the same h. Test scoring
reproduces kernel_baseline.LiRacine.score (asserted for LR).

Usage
  python experiments/kernel_saturation_check.py run [--workers 3]
                                               -> results/tables/kernel_saturation/
  python experiments/kernel_saturation_check.py report
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "3")

import sys
import json
import time
import pathlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments import kernel_baseline as KB  # noqa: E402

OUT = ROOT / "results" / "tables" / "kernel_saturation"
DS = "nba"
SEED = 42                                   # NBA has a fixed split; any seed gives it
VARIANTS = {"LR": (False, False), "LR+free": (False, True),
            "LR+sat": (True, False), "PatSat": (True, True)}
BASE = {"LR+free": "LR", "PatSat": "LR+sat"}
TAUS = (1e-4, 1e-3, 1e-2, 1e-1)
LOGLAM = (float(np.log(KB.LAM_MIN)), 0.0)
LOGKAP = (float(np.log(1e-3)), float(np.log(1e7)))
BETA = (-8.0, 8.0)


# ------------------------------------------------------------------ data and patterns
def load():
    from experiments import datasets as D
    cfg = D.DATASETS[DS]
    tr, va, te = D.splits_for_seed(DS, SEED)
    return cfg["cat_cols"], cfg["target"], tr, va, te


def setup():
    """Training codes, validation pattern counts, and the sparse maps that give the
    per-pattern CDF sums (as LiRacineCRPS.fit)."""
    cat, tgt, tr, va, te = load()
    lr = KB.LiRacine(cat, tgt).fit(tr)              # codes and the LS-CV lambda (a start)
    X, y = lr.X_, lr.y_
    n, D = X.shape
    P2 = 1 << D
    Xv = lr._codes(va)
    yv = va[tgt].to_numpy(float)
    m = len(yv)
    uX, inv = np.unique(X, axis=0, return_inverse=True)
    inv = np.ravel(inv)
    U = len(uX)
    code = np.zeros((m, U), np.int64)
    for j in range(D):
        code |= (Xv[:, j, None] == uX[None, :, j]).astype(np.int64) << j
    A = sparse.csr_matrix((np.ones(m * U), ((np.arange(m)[:, None] * P2 + code).ravel(),
                                            np.tile(np.arange(U), m))), shape=(m * P2, U))
    Bu = sparse.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(U, n))
    Nq = np.asarray(A @ np.bincount(inv, minlength=U).astype(float)).reshape(m, P2)
    notbits = np.array([[not ((P >> j) & 1) for j in range(D)] for P in range(P2)], float)
    h0 = 1.06 * y.std() * n ** (-0.2)
    hs = h0 * KB.H_MULT
    t = np.linspace(min(y.min(), yv.min()) - 4 * hs.max(),
                    max(y.max(), yv.max()) + 4 * hs.max(), lr.T)
    d = np.diff(t)
    wt = np.zeros(len(t)); wt[:-1] += 0.5 * d; wt[1:] += 0.5 * d     # = KB._trapz
    return dict(lr=lr, X=X, y=y, yv=yv, A=A, Bu=Bu, Nq=Nq, notbits=notbits, h0=h0,
                hs=hs, t=t, wt=wt, step=(t[None, :] >= yv[:, None]).astype(float),
                te=te, tgt=tgt, P2=P2, D=D)


def pattern_means(st, h):
    """Fbar_P(t | x_q) on the validation grid, shape (m, 2^D, T); zero where N_P = 0."""
    Phi = norm.cdf((st["t"][None, :] - st["y"][:, None]) / h)
    S = np.asarray(st["A"] @ np.asarray(st["Bu"] @ Phi))
    S = S.reshape(len(st["yv"]), st["P2"], len(st["t"]))
    S /= np.maximum(st["Nq"], 1.0)[:, :, None]
    return S


# ------------------------------------------------------------------ weights and objective
def unpack(theta, variant, D, P2):
    sat, free = VARIANTS[variant]
    loglam, k = theta[:D], D
    logk = theta[k] if sat else None
    k += sat
    beta = theta[k:k + P2] if free else None
    return loglam, logk, beta


def log_g(N, notbits, loglam, logk, beta):
    """log g_P per row (rows of N are inputs), -inf where N_P = 0."""
    mask = N > 0
    with np.errstate(divide="ignore"):
        lg = np.where(mask, np.log(N), -np.inf)
    if logk is not None:
        lg = lg - np.log(N + np.exp(logk))
    lg = lg + (notbits @ loglam)[None, :]
    if beta is not None:
        lg = lg + beta[None, :]
    return np.where(mask, lg, -np.inf)


def softmax(lg):
    a = np.exp(lg - lg.max(axis=1, keepdims=True))
    return a / a.sum(axis=1, keepdims=True)


def objective(theta, variant, Fbar, N, step, wt, notbits, tau, c0, rows_out=False):
    D, P2 = notbits.shape[1], notbits.shape[0]
    sat, free = VARIANTS[variant]
    loglam, logk, beta = unpack(theta, variant, D, P2)
    a = softmax(log_g(N, notbits, loglam, logk, beta))
    F = np.matmul(a[:, None, :], Fbar)[:, 0, :]
    E = F - step
    rows = (E * E) @ wt
    if rows_out:
        return rows
    R = 2.0 * E * wt[None, :]
    u = np.matmul(Fbar, R[:, :, None])[:, :, 0]
    v = (F * R).sum(axis=1)
    G = a * (u - v[:, None])                         # d row CRPS / d log g_P
    m = len(rows)
    Gm = G.sum(axis=0) / m
    grad = [notbits.T @ Gm]
    if sat:
        kap = np.exp(logk)
        grad.append([float((G * (-kap / (N + kap))).sum() / m)])
    if free:
        grad.append(Gm)
    grad = np.concatenate([np.ravel(g) for g in grad]) / c0
    J = rows.mean() / c0
    if free:
        J += 0.5 * tau * float(beta @ beta)
        grad[-P2:] += tau * beta
    return J, grad


def bounds(variant, D, P2):
    sat, free = VARIANTS[variant]
    return [LOGLAM] * D + [LOGKAP] * sat + [BETA] * (P2 * free)


def fit(variant, Fbar, N, step, wt, notbits, starts, tau=0.0, c0=1.0):
    D, P2 = notbits.shape[1], notbits.shape[0]
    best = None
    for x0 in starts:
        r = minimize(objective, x0, jac=True, method="L-BFGS-B",
                     args=(variant, Fbar, N, step, wt, notbits, tau, c0),
                     bounds=bounds(variant, D, P2),
                     options=dict(maxiter=2000, ftol=1e-12, gtol=1e-8))
        if best is None or r.fun < best.fun:
            best = r
    return best.x


def starts_for(variant, st, base_theta=None):
    D, P2 = st["D"], st["P2"]
    lam_ls = np.log(np.clip(st["lr"].lam_, KB.LAM_MIN, 1.0))
    lams = [lam_ls, np.full(D, np.log(0.05)), np.full(D, np.log(0.3))]
    sat, free = VARIANTS[variant]
    if free:
        return [np.concatenate([base_theta, np.zeros(P2)])]
    if sat:
        return [np.concatenate([l, [k]]) for l in lams for k in (0.0, np.log(1e6))]
    return lams


def grad_check(st, h):
    """Analytic against central-difference gradient (PatSat, 40 validation rows)."""
    rng = np.random.default_rng(0)
    idx = rng.choice(len(st["yv"]), 40, replace=False)
    Fbar = pattern_means(st, h)[idx]
    th = np.concatenate([np.log(rng.uniform(0.05, 0.9, st["D"])), [np.log(3.0)],
                         rng.normal(0, 0.3, st["P2"])])
    args = ("PatSat", Fbar, st["Nq"][idx], st["step"][idx], st["wt"], st["notbits"], 0.01, 500.0)
    _, g = objective(th, *args)
    for k in list(range(st["D"] + 1)) + [st["D"] + 1 + 5, st["D"] + 1 + st["P2"] - 1]:
        e = np.zeros_like(th); e[k] = 1e-6
        num = (objective(th + e, *args)[0] - objective(th - e, *args)[0]) / 2e-6
        assert abs(num - g[k]) <= 1e-5 * max(1.0, abs(num)), (k, num, g[k])


# ------------------------------------------------------------------ jobs
_ST = None


def _state():
    global _ST
    if _ST is None:
        _ST = setup()
    return _ST


def job_h(ih, variants, taus=None, base=None):
    """Fit the given variants at the ih-th bandwidth on all validation rows."""
    st = _state()
    h = float(st["hs"][ih])
    Fbar = pattern_means(st, h)
    c0 = float(objective(np.log(np.clip(st["lr"].lam_, KB.LAM_MIN, 1.0)), "LR", Fbar,
                         st["Nq"], st["step"], st["wt"], st["notbits"], 0.0, 1.0)[0])
    out = {}
    for v in variants:
        bt = None if v not in BASE else np.asarray(base[BASE[v]][str(ih)]["theta"])
        th = fit(v, Fbar, st["Nq"], st["step"], st["wt"], st["notbits"],
                 starts_for(v, st, bt), tau=(taus or {}).get(v, 0.0), c0=c0)
        rows = objective(th, v, Fbar, st["Nq"], st["step"], st["wt"], st["notbits"],
                         0.0, 1.0, rows_out=True)
        out[v] = dict(h=h, theta=th.tolist(), rows=rows.tolist(), crps=float(rows.mean()))
    return ih, out


def job_tau(ih, variant, tau, base_theta):
    """Two-fold cross-validated validation CRPS of a beta variant at one ridge weight."""
    st = _state()
    h = float(st["hs"][ih])
    Fbar = pattern_means(st, h)
    m = len(st["yv"])
    perm = np.random.default_rng(0).permutation(m)
    folds = (perm[: m // 2], perm[m // 2:])
    c0 = 1.0
    tot = 0.0
    for a, b in (folds, folds[::-1]):
        args = (st["Nq"][a], st["step"][a], st["wt"], st["notbits"])
        c0 = float(objective(base_theta, BASE[variant], Fbar[a], *args, 0.0, 1.0)[0])
        th = fit(variant, Fbar[a], *args, [np.concatenate([base_theta, np.zeros(st["P2"])])],
                 tau=tau, c0=c0)
        tot += float(objective(th, variant, Fbar[b], st["Nq"][b], st["step"][b], st["wt"],
                               st["notbits"], 0.0, 1.0, rows_out=True).sum())
    return variant, tau, tot / m


def paired(res):
    """Indices chosen by the paired one-standard-error rule and by the minimum."""
    rows = [np.asarray(res[str(i)]["rows"]) for i in range(len(res))]
    sc = np.array([r.mean() for r in rows])
    i_min = int(np.argmin(sc))
    ok = [i for i, r in enumerate(rows)
          if (r - rows[i_min]).mean() <= (r - rows[i_min]).std(ddof=1) / np.sqrt(len(r)) + 1e-15]
    return max(ok), i_min


# ------------------------------------------------------------------ test scoring
def test_rows(st, variant, theta, h, chunk=250, T=2048):
    """Per-row test CRPS (trapezoid on the grid of LiRacine.score), LS of the recorded
    outcome, and mean."""
    from experiments import datasets as D
    from smm.scoring import interval_prob_std
    X, y = st["X"], st["y"]
    te = st["te"]
    Xte = st["lr"]._codes(te)
    yte = te[st["tgt"]].to_numpy(float)
    bl, bh = D.recorded_interval(DS, yte)
    t = np.linspace(min(y.min(), yte.min()) - 6 * h, max(y.max(), yte.max()) + 6 * h, T)
    Phi = norm.cdf((t[None, :] - y[:, None]) / h)
    loglam, logk, beta = unpack(np.asarray(theta), variant, st["D"], st["P2"])
    P2 = st["P2"]
    crps, ls, mean = [], [], []
    for a in range(0, len(Xte), chunk):
        xb = Xte[a:a + chunk]
        c = len(xb)
        code = np.zeros((c, len(y)), np.int64)
        for j in range(st["D"]):
            code |= (xb[:, j, None] == X[None, :, j]).astype(np.int64) << j
        N = np.bincount((code + P2 * np.arange(c)[:, None]).ravel(),
                        minlength=c * P2).reshape(c, P2).astype(float)
        a_ = softmax(log_g(N, st["notbits"], loglam, logk, beta))
        w = (a_ / np.maximum(N, 1.0))[np.arange(c)[:, None], code]
        F = w @ Phi
        yy = yte[a:a + c]
        crps.append(KB._trapz((F - (t[None, :] >= yy[:, None])) ** 2, t))
        pk = interval_prob_std((bl[a:a + c, None] - y[None, :]) / h,
                               (bh[a:a + c, None] - y[None, :]) / h, norm.cdf, norm.sf)
        ls.append(-np.log(np.maximum((w * pk).sum(axis=1), 1e-300)))
        mean.append(w @ y)
    return np.concatenate(crps), np.concatenate(ls), np.concatenate(mean), yte


# ------------------------------------------------------------------ driver
def _save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(obj))


def _load(name):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else None


def run(workers):
    ctx = mp.get_context("spawn")
    st = _state()
    nh = len(st["hs"])
    grad_check(st, float(st["hs"][nh // 2]))
    print("gradient check passed", flush=True)

    def phase(name, variants, taus=None, base=None):
        res = _load(name)
        if res is None:
            res = {v: {} for v in variants}
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
                for ih, out in ex.map(job_h, range(nh), [variants] * nh, [taus] * nh,
                                      [base] * nh):
                    for v, r in out.items():
                        res[v][str(ih)] = r
                    print(f"{name} h[{ih}]: " + "  ".join(
                        f"{v} {r['crps']:.2f}" for v, r in out.items()), flush=True)
            _save(name, res)
        return res

    t0 = time.perf_counter()
    base = phase("phase1.json", ["LR", "LR+sat"])
    tau_res = _load("tau.json")
    if tau_res is None:
        tau_res = {}
        jobs = []
        for v in BASE:
            ih = paired(base[BASE[v]])[0]
            bt = np.asarray(base[BASE[v]][str(ih)]["theta"])
            jobs += [(ih, v, tau, bt) for tau in TAUS]
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for v, tau, cv in ex.map(job_tau, *zip(*jobs)):
                tau_res.setdefault(v, {})[str(tau)] = cv
                print(f"tau {v} {tau:g}: two-fold validation CRPS {cv:.2f}", flush=True)
        _save("tau.json", tau_res)
    taus = {v: float(min(r, key=r.get)) for v, r in tau_res.items()}
    print("chosen ridge weights:", taus, flush=True)
    free = phase("phase2.json", list(BASE), taus=taus, base=base)
    res = {**base, **free}

    test = {}
    for v, r in res.items():
        ip, im = paired(r)
        for which, ih in (("paired", ip), ("min", im)):
            th, h = r[str(ih)]["theta"], r[str(ih)]["h"]
            crps, ls, mean, yte = test_rows(st, v, th, h)
            test[f"{v}|{which}"] = dict(h=h, h_mult=h / st["h0"], theta=th,
                                        val_crps=r[str(ih)]["crps"], crps=crps.tolist(),
                                        ls=ls.tolist(), mean=mean.tolist())
            print(f"test {v} ({which}, h={h:.2f}): CRPS {crps.mean():.2f}  LS {ls.mean():.4f}"
                  f"  RMSE {np.sqrt(np.mean((mean - yte) ** 2)):.1f}", flush=True)

    # scoring check: LR through this code equals LiRacine.score at the same bandwidths
    ip, _ = paired(res["LR"])
    lr = st["lr"]
    lam0, h0_ = lr.lam_.copy(), lr.h_
    lr.lam_ = np.exp(np.asarray(res["LR"][str(ip)]["theta"]))
    lr.h_ = res["LR"][str(ip)]["h"]
    yte = st["te"][st["tgt"]].to_numpy(float)
    from experiments import datasets as D
    dens, _ = lr.score(st["te"], bins=D.recorded_interval(DS, yte), zero=D.recorded_zero(DS, yte))
    lr.lam_, lr.h_ = lam0, h0_
    mine = test["LR|paired"]
    assert np.isclose(np.mean(mine["crps"]), dens["CRPS"], rtol=1e-9), (np.mean(mine["crps"]), dens["CRPS"])
    assert np.isclose(np.mean(mine["ls"]), dens["LS"], rtol=1e-9), (np.mean(mine["ls"]), dens["LS"])
    print(f"scoring check passed: LR test CRPS {dens['CRPS']:.4f}, LS {dens['LS']:.5f}", flush=True)
    _save("test.json", dict(test=test, taus=taus, yte=yte.tolist(),
                            seconds=time.perf_counter() - t0))


def report():
    import pandas as pd
    from experiments.hsmm_root_controls import stratum
    T = _load("test.json")
    test, yte = T["test"], np.asarray(T["yte"])
    cat, tgt, tr, va, te = load()
    R = pd.read_parquet(ROOT / "results_manifest" / "hsmm_root_controls_rows.parquet")
    H = R[(R.dataset == DS) & (R.method == "H-SMM-K")]
    seeds = sorted(H.seed.unique())
    Hc = H.pivot(index="row", columns="seed", values="crps").sort_index()
    Hl = H.pivot(index="row", columns="seed", values="ls").sort_index()
    meta = H[H.seed == seeds[0]].set_index("row").sort_index()
    assert len(Hc) == len(yte)
    strat = stratum(meta.n_full.to_numpy(), meta.unseen.to_numpy())
    team = te["home_team"].to_numpy()
    hbar = Hc.mean(axis=1).to_numpy()
    print(f"H-SMM-K: CRPS {hbar.mean():.2f} (seed means {Hc.mean().min():.2f}-{Hc.mean().max():.2f}),"
          f" LS {Hl.to_numpy().mean():.4f}")
    print(f"ridge weights: {T['taus']}")

    def clustered_rel(d, base, g):
        """Relative difference of sums (%) and its standard error clustered by g."""
        tot = d.sum() / base.sum()
        e = pd.Series(d - tot * base).groupby(g).sum().to_numpy()
        G = len(e)
        return 100 * tot, 100 * np.sqrt(G / (G - 1) * (e ** 2).sum()) / base.sum()

    rows = []
    for key, r in test.items():
        v, which = key.split("|")
        c, l = np.asarray(r["crps"]), np.asarray(r["ls"])
        rel, se = clustered_rel(c - hbar, hbar, team)
        wins = int((c.mean() < Hc.mean()).sum())
        rec = dict(variant=v, rule=which, h_mult=round(r["h_mult"], 4), val=round(r["val_crps"], 2),
                   CRPS=round(c.mean(), 2), LS=round(l.mean(), 4),
                   RMSE=round(float(np.sqrt(np.mean((np.asarray(r["mean"]) - yte) ** 2))), 1),
                   vs_HSMMK=f"{rel:+.2f} (se {se:.2f} by home team)", wins=f"{wins}/{len(seeds)}")
        sat, free = VARIANTS[v]
        th = np.asarray(r["theta"])
        rec["lambda"] = " ".join(f"{x:.3f}" for x in np.exp(th[:len(cat)]))
        if sat:
            rec["kappa"] = f"{np.exp(th[len(cat)]):.3g}"
        for s in ("new", "absent", "one", "mid", "many"):
            k = strat == s
            if k.sum() >= 20:
                rec[f"{s} ({100 * k.mean():.0f}%)"] = f"{100 * (c[k].sum() / hbar[k].sum() - 1):+.1f}"
        rows.append(rec)
    df = pd.DataFrame(rows)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(df.to_string(index=False))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3)
