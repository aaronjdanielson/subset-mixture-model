"""
Count saturation and free per-pattern weights for the categorical kernel estimator,
checked against H-SMM-K on the six benchmarks. Exploratory; not used in the paper.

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
and the same validation rows (at most 2000, the same subsample) choose the parameters.
For each h in kernel_baseline.H_MULT the parameters minimize the mean validation CRPS
(analytic gradients, L-BFGS-B, starts at the least-squares cross-validated lambda and at
lambda = 0.05 and 0.3), and h is chosen by the paired one-standard-error rule. The ridge
weight is chosen by two-fold cross-validation within the validation rows, at the h
chosen for the variant without beta; the beta variants start from that variant's optimum
at the same h. Test scoring reproduces kernel_baseline.LiRacine.score (asserted for LR).

Usage
  python experiments/kernel_saturation_check.py run [--workers 3] [--datasets nba,...]
                                               -> results/tables/kernel_saturation/
  python experiments/kernel_saturation_check.py report
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
import json
import time
import pathlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from scipy import sparse
from scipy.optimize import minimize
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from experiments import kernel_baseline as KB  # noqa: E402

OUT = ROOT / "results" / "tables" / "kernel_saturation"
ORDER = ["nba", "ames_housing", "bike_sharing", "forest_fires", "student_performance",
         "diamonds"]
SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]
VARIANTS = {"LR": (False, False), "LR+free": (False, True),
            "LR+sat": (True, False), "PatSat": (True, True)}
BASE = {"LR+free": "LR", "PatSat": "LR+sat"}
TAUS = (1e-4, 1e-3, 1e-2, 1e-1)
LOGLAM = (float(np.log(KB.LAM_MIN)), 0.0)
LOGKAP = (float(np.log(1e-3)), float(np.log(1e7)))
BETA = (-8.0, 8.0)
N_SELECT = 2000                     # as LiRacineCRPS.fit


# ------------------------------------------------------------------ data and patterns
def setup(ds, seed):
    """Training codes, validation pattern counts, and the sparse maps that give the
    per-pattern CDF sums (as LiRacineCRPS.fit, with its validation subsample)."""
    from experiments import datasets as D
    cfg = D.DATASETS[ds]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(ds, seed)
    lr = KB.LiRacine(cat, tgt).fit(tr)              # codes and the LS-CV lambda (a start)
    X, y = lr.X_, lr.y_
    n, D_ = X.shape
    P2 = 1 << D_
    Xv = lr._codes(va)
    yv = va[tgt].to_numpy(float)
    sel = np.random.default_rng(lr.seed + 1).choice(len(Xv), min(len(Xv), N_SELECT),
                                                    replace=False)
    Xv, yv = Xv[sel], yv[sel]
    m = len(yv)
    uX, inv = np.unique(X, axis=0, return_inverse=True)
    inv = np.ravel(inv)
    U = len(uX)
    code = np.zeros((m, U), np.int64)
    for j in range(D_):
        code |= (Xv[:, j, None] == uX[None, :, j]).astype(np.int64) << j
    A = sparse.csr_matrix((np.ones(m * U), ((np.arange(m)[:, None] * P2 + code).ravel(),
                                            np.tile(np.arange(U), m))), shape=(m * P2, U))
    Bu = sparse.csr_matrix((np.ones(n), (inv, np.arange(n))), shape=(U, n))
    Nq = np.asarray(A @ np.bincount(inv, minlength=U).astype(float)).reshape(m, P2)
    notbits = np.array([[not ((P >> j) & 1) for j in range(D_)] for P in range(P2)], float)
    h0 = 1.06 * y.std() * n ** (-0.2)
    hs = h0 * KB.H_MULT
    t = np.linspace(min(y.min(), yv.min()) - 4 * hs.max(),
                    max(y.max(), yv.max()) + 4 * hs.max(), lr.T)
    d = np.diff(t)
    wt = np.zeros(len(t)); wt[:-1] += 0.5 * d; wt[1:] += 0.5 * d     # = KB._trapz
    return dict(ds=ds, seed=seed, cat=cat, lr=lr, X=X, y=y, yv=yv, A=A, Bu=Bu, Nq=Nq,
                notbits=notbits, h0=h0, hs=hs, t=t, wt=wt,
                step=(t[None, :] >= yv[:, None]).astype(float),
                te=te, tgt=tgt, P2=P2, D=D_)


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
    idx = rng.choice(len(st["yv"]), min(40, len(st["yv"])), replace=False)
    Fbar = pattern_means(st, h)[idx]
    th = np.concatenate([np.log(rng.uniform(0.05, 0.9, st["D"])), [np.log(3.0)],
                         rng.normal(0, 0.3, st["P2"])])
    args = ("PatSat", Fbar, st["Nq"][idx], st["step"][idx], st["wt"], st["notbits"], 0.01,
            float(np.std(st["y"])))
    _, g = objective(th, *args)
    for k in list(range(st["D"] + 1)) + [st["D"] + 1 + 5, st["D"] + 1 + st["P2"] - 1]:
        e = np.zeros_like(th); e[k] = 1e-6
        num = (objective(th + e, *args)[0] - objective(th - e, *args)[0]) / 2e-6
        assert abs(num - g[k]) <= 1e-5 * max(1.0, abs(num)), (k, num, g[k])


def paired(rows):
    """Indices chosen by the paired one-standard-error rule and by the minimum."""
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
    bl, bh = D.recorded_interval(st["ds"], yte)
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


# ------------------------------------------------------------------ one dataset and seed
def job(ds, seed):
    from experiments import datasets as D
    t0 = time.perf_counter()
    st = setup(ds, seed)
    nh = len(st["hs"])
    args = lambda Fb, idx=slice(None): (Fb[idx], st["Nq"][idx], st["step"][idx], st["wt"],
                                        st["notbits"])
    lam_ls = np.log(np.clip(st["lr"].lam_, KB.LAM_MIN, 1.0))
    Fbars, c0s = {}, {}

    def fbar(ih):
        if ih not in Fbars:
            Fbars.clear()                            # keep one bandwidth in memory
            Fbars[ih] = pattern_means(st, float(st["hs"][ih]))
            c0s[ih] = float(objective(lam_ls, "LR", *args(Fbars[ih]), 0.0, 1.0)[0])
        return Fbars[ih], c0s[ih]

    res = {v: [None] * nh for v in VARIANTS}

    def fit_all(variants, taus=None):
        for ih in range(nh):
            Fb, c0 = fbar(ih)
            for v in variants:
                bt = None if v not in BASE else res[BASE[v]][ih][0]
                th = fit(v, *args(Fb), starts_for(v, st, bt),
                         tau=(taus or {}).get(v, 0.0), c0=c0)
                res[v][ih] = (th, objective(th, v, *args(Fb), 0.0, 1.0, rows_out=True))

    fit_all(["LR", "LR+sat"])
    m = len(st["yv"])
    perm = np.random.default_rng(0).permutation(m)
    folds = (perm[: m // 2], perm[m // 2:])
    taus, tau_cv = {}, {}
    for v, b in BASE.items():
        ih = paired([r[1] for r in res[b]])[0]
        Fb, _ = fbar(ih)
        bt = res[b][ih][0]
        cv = {}
        for tau in TAUS:
            tot = 0.0
            for fa, fb in (folds, folds[::-1]):
                c0 = float(objective(bt, b, *args(Fb, fa), 0.0, 1.0)[0])
                th = fit(v, *args(Fb, fa), [np.concatenate([bt, np.zeros(st["P2"])])],
                         tau=tau, c0=c0)
                tot += float(objective(th, v, *args(Fb, fb), 0.0, 1.0, rows_out=True).sum())
            cv[tau] = tot / m
        taus[v] = min(cv, key=cv.get)
        tau_cv[v] = {str(k): x for k, x in cv.items()}
    fit_all(list(BASE), taus)

    yte = st["te"][st["tgt"]].to_numpy(float)
    out = dict(dataset=ds, seed=seed, h0=st["h0"], taus=taus, tau_cv=tau_cv,
               val={v: [float(r[1].mean()) for r in res[v]] for v in VARIANTS}, test={})
    scored = {}
    for v in VARIANTS:
        ip, im = paired([r[1] for r in res[v]])
        for which, ih in (("paired", ip), ("min", im)):
            if (v, ih) not in scored:
                th, h = res[v][ih][0], float(st["hs"][ih])
                crps, ls, mean, _ = test_rows(st, v, th, h)
                scored[(v, ih)] = dict(ih=ih, h=h, theta=th.tolist(), val_crps=float(res[v][ih][1].mean()),
                                       CRPS=float(crps.mean()), LS=float(ls.mean()),
                                       RMSE=float(np.sqrt(np.mean((mean - yte) ** 2))),
                                       crps=crps.tolist(), ls=ls.tolist())
            out["test"][f"{v}|{which}"] = scored[(v, ih)]

    # scoring check: LR through this code equals LiRacine.score at the same bandwidths
    r = out["test"]["LR|paired"]
    lr = st["lr"]
    lr.lam_, lr.h_ = np.exp(np.asarray(r["theta"])), r["h"]
    dens, _ = lr.score(st["te"], bins=D.recorded_interval(ds, yte), zero=D.recorded_zero(ds, yte))
    assert np.isclose(r["CRPS"], dens["CRPS"], rtol=1e-8), (r["CRPS"], dens["CRPS"])
    assert np.isclose(r["LS"], dens["LS"], rtol=1e-8), (r["LS"], dens["LS"])
    out["seconds"] = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{ds}_s{seed}.json").write_text(json.dumps(out))
    return ds, seed, out["seconds"], {k.split("|")[0]: (x["CRPS"], x["LS"])
                                      for k, x in out["test"].items() if k.endswith("paired")}


def run(workers, datasets):
    from experiments import datasets as D
    st = setup("nba", 42)
    grad_check(st, float(st["hs"][6]))
    del st
    print("gradient check passed", flush=True)
    jobs = [(ds, s) for ds in datasets
            for s in (SEEDS[:1] if D.DATASETS[ds].get("fixed_split") else SEEDS)
            if not (OUT / f"{ds}_s{s}.json").exists()]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        futs = [ex.submit(job, ds, s) for ds, s in jobs]
        for f in as_completed(futs):
            try:
                ds, s, dt, r = f.result()
                print(f"{ds} seed={s} ({dt:.0f}s): " + "  ".join(
                    f"{k} {c:.4g}/{l:.3f}" for k, (c, l) in r.items()), flush=True)
            except Exception as e:
                print(f"job failed: {e!r}", flush=True)


# ------------------------------------------------------------------ report
def report():
    import pandas as pd
    B = pd.read_parquet(ROOT / "results_manifest" / "hsmm_benchmarks.parquet")
    R = pd.read_parquet(ROOT / "results_manifest" / "hsmm_root_controls_rows.parquet")
    from experiments.hsmm_root_controls import stratum
    lines = []
    for ds in ORDER:
        files = sorted(OUT.glob(f"{ds}_s*.json"))
        if not files:
            continue
        J = {json.loads(p.read_text())["seed"]: json.loads(p.read_text()) for p in files}
        b = B[B.dataset == ds]
        H = b[b.method == "KH-SMM"].set_index("seed")
        L = b[b.method == "LiRacine-CRPS"].set_index("seed")
        seeds = sorted(H.index) if len(J) == 1 else sorted(J)
        rows = []
        for v in VARIANTS:
            c = np.array([J[s if len(J) > 1 else next(iter(J))]["test"][f"{v}|paired"]["CRPS"] for s in seeds])
            l = np.array([J[s if len(J) > 1 else next(iter(J))]["test"][f"{v}|paired"]["LS"] for s in seeds])
            hc, hl = H.loc[seeds, "CRPS"].to_numpy(), H.loc[seeds, "LS"].to_numpy()
            rows.append(dict(variant=v, CRPS=c.mean(), vs_HSMMK=100 * (c.mean() / hc.mean() - 1),
                             wins=f"{int((c < hc).sum())}/{len(seeds)}", LS=l.mean(),
                             dLS=float((l - hl).mean()), lsw=f"{int((l < hl).sum())}/{len(seeds)}"))
        lr_check = max(abs(J[s]["test"]["LR|paired"]["CRPS"] / L.loc[s, "CRPS"] - 1) for s in J)
        df = pd.DataFrame(rows)
        lines.append(f"\n{ds}: H-SMM-K CRPS {H.loc[seeds, 'CRPS'].mean():.4g}, LS "
                     f"{H.loc[seeds, 'LS'].mean():.4f}; {len(J)} fit(s); LR vs manifest "
                     f"LiRacine-CRPS: max relative CRPS difference {100 * lr_check:.2f}%")
        lines.append(df.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        # support strata (per-row H-SMM-K CRPS from the root controls)
        h = R[(R.dataset == ds) & (R.method == "H-SMM-K")]
        if len(h):
            st_rows = []
            for v in ("LR+sat", "PatSat"):
                num, den, cnt = {}, {}, {}
                for s in seeds:
                    jj = J[s if len(J) > 1 else next(iter(J))]
                    hs_ = h[h.seed == s].sort_values("row")
                    k = stratum(hs_.n_full.to_numpy(), hs_.unseen.to_numpy())
                    c = np.asarray(jj["test"][f"{v}|paired"]["crps"])
                    for key in np.unique(k):
                        num[key] = num.get(key, 0) + c[k == key].sum()
                        den[key] = den.get(key, 0) + hs_.crps.to_numpy()[k == key].sum()
                        cnt[key] = cnt.get(key, 0) + (k == key).sum()
                tot = sum(cnt.values())
                st_rows.append({"variant": v, **{f"{key} ({100 * cnt[key] / tot:.0f}%)":
                                                 f"{100 * (num[key] / den[key] - 1):+.1f}"
                                                 for key in ("new", "absent", "one", "mid", "many")
                                                 if cnt.get(key, 0) >= 20}})
            lines.append("  CRPS vs H-SMM-K by support of the full combination (%):")
            lines.append(pd.DataFrame(st_rows).to_string(index=False))
        kap = [np.exp(J[s]["test"]["LR+sat|paired"]["theta"][len(J[s]["test"]["LR|paired"]["theta"])])
               for s in J]
        hm = [J[s]["test"]["PatSat|paired"]["h"] / J[s]["h0"] for s in J]
        lines.append(f"  LR+sat kappa median {np.median(kap):.3g}; PatSat h/h0 median {np.median(hm):.3g}; "
                     f"ridge weights {sorted({str(J[s]['taus']) for s in J})}")
    print("\n".join(lines))


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report()
    else:
        ds = (sys.argv[sys.argv.index("--datasets") + 1].split(",") if "--datasets" in sys.argv
              else ORDER)
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 3, ds)
