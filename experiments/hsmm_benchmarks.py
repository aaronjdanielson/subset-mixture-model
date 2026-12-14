"""
Benchmarks for the hierarchical SMM paper (paper/hsmm_paper.tex, Sec. 5).

For each dataset x seed (ten seeds; for NBA the seeds share its fixed temporal split
and vary only the cross-fitting folds and the initialization):
  * baselines        experiments.tuned_baselines (LightGBM, CatBoost, NGBoost and the
                     conformal variants tuned by validation CRPS; global mean, linear and
                     Bayesian ridge regression as in experiments.baselines)
  * SMM-global       globally centered SMM (pool_location = pool_scale = False)
  * H-SMM            hierarchical SMM, location and scale pooled (gate off)
  * H-SMM-location   only the location prior centered on the parents
  * H-SMM-scale      only the scale prior centered on the parents
  * H-SMM-equal      H-SMM with equal parent weights instead of precision weights
Kernel methods (kernel cells, categorical kernel regression) run in
experiments/kernel_cells_bench.py and are merged into the same outputs.
Every SMM arm uses the same dictionary (full powerset), folds, optimizer and gamma grid
{0, 0.5, 1} selected by validation log score, so the arms differ only in where cells
borrow. SMM-global at gamma = 0 is the ordinary SMM.

Per-row test scores are kept for every method: log density, squared error, 95%
coverage, log score of the recorded outcome (ls), and the randomized PIT (pit) with
U ~ Uniform(0, 1) drawn from a seed-specific generator shared by all methods, plus
outcome-independent training-support statistics of each input.

Usage
  python experiments/hsmm_benchmarks.py run [--workers 12]  -> results/tables/hsmm_bench10/
  python experiments/hsmm_benchmarks.py combine             -> results/tables/hsmm_benchmarks/<dataset>.*
  python experiments/hsmm_benchmarks.py --merge             -> manifest stems hsmm_benchmarks,
                                                               hsmm_benchmarks_summary, hsmm_rows
"""

import sys
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch)
import numpy as np
import pandas as pd
experiments.ompfix.pin_torch()

from smm import HRSMM, HierarchicalCellConfig
from experiments import datasets as D, metrics as M, manifest as Man

SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]
GAMMAS = (0.0, 0.5, 1.0)
ARMS = {                                   # (pool_location, pool_scale, parent_policy)
    "SMM-global": (False, False, "inverse_variance_mixture"),
    "H-SMM": (True, True, "inverse_variance_mixture"),
    "H-SMM-location": (True, False, "inverse_variance_mixture"),
    "H-SMM-scale": (False, True, "inverse_variance_mixture"),
    "H-SMM-equal": (True, True, "equal"),
}
ORDER = ["diamonds", "nba", "ames_housing", "bike_sharing", "forest_fires", "student_performance"]
OUT = ROOT / "results" / "tables" / "hsmm_benchmarks"
JOBS = ROOT / "results" / "tables" / "hsmm_bench10"
METRICS = ["RMSE", "MAE", "NLL", "CRPS", "LS", "Cov95", "IS95", "Width"]


def pit_uniforms(seed, n):
    """Seed-specific uniforms for the randomized PIT, shared by every method."""
    return np.random.default_rng(10_000 + seed).uniform(size=n)


def randomized_pit(F_lo, F_hi, u):
    F_lo, F_hi = np.nan_to_num(F_lo, nan=0.0), np.nan_to_num(F_hi, nan=1.0)
    return np.clip(F_lo + u * (F_hi - F_lo), 0.0, 1.0)


def fit_arm(cat, tgt, seed, loc, scale, policy, tr, va):
    """Fit one SMM arm for each gamma; keep the best validation log score."""
    yva = va[tgt].to_numpy(float)
    best, t_total = (np.inf, None, None, None), 0.0
    for g in GAMMAS:
        t0 = time.perf_counter()
        m = HRSMM(cat, tgt, hierarchy=HierarchicalCellConfig(
                      order_gamma=g, pool_location=loc, pool_scale=scale,
                      parent_policy=policy),
                  **{**D.SMM_DEFAULTS, "laplace": False, "seed": seed}).fit(tr, va)
        dt = time.perf_counter() - t0
        t_total += dt
        v = m.nll(va, yva)
        if v < best[0]:
            best = (v, m, g, dt)
    return best[1], best[2], best[3], t_total


def support_stats(m, te):
    """Outcome-independent support of each test input in the training cells."""
    c = m.predictor_._components(m._prep(te))
    n, mask = c["n"], c["mask"]
    orders = np.array([len(s) for s in m.subsets_])
    full = int(np.argmax(orders))                             # the all-features subset
    max_obs = np.where(mask, orders[None, :], 0).max(axis=1)
    return pd.DataFrame({"n_full": np.where(mask[:, full], n[:, full], 0).astype(int),
                         "max_order_obs": max_obs.astype(int)})


def base_job(name, seed):
    from scipy.stats import norm
    from experiments import tuned_baselines as TB
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    bins, zero = D.recorded_interval(name, y), D.recorded_zero(name, y)
    u = pit_uniforms(seed, len(y))
    t0 = time.perf_counter()
    preds = TB.run_all(tr, va, te, cat, tgt)
    elapsed = time.perf_counter() - t0
    rows, per = [], []
    for meth, (p, params) in preds.items():
        res = M.score(p, y, bins=bins, zero=zero)
        rows.append(dict(dataset=name, method=meth, seed=seed, gamma=np.nan,
                         fit_seconds=elapsed, params=str(params) if params else "", **res))
        mean = np.asarray(p.mean, float)
        sd = (np.maximum(np.asarray(p.std, float), 1e-12) if p.std is not None else
              np.maximum((np.asarray(p.hi) - np.asarray(p.lo)) / (2 * norm.ppf(0.975)), 1e-12))
        lo95, hi95 = ((np.asarray(p.lo), np.asarray(p.hi)) if p.lo is not None
                      else (mean - norm.ppf(0.975) * sd, mean + norm.ppf(0.975) * sd))
        per.append(pd.DataFrame({
            "dataset": name, "seed": seed, "method": meth, "row": np.arange(len(y)), "y": y,
            "nll": -norm.logpdf(y, mean, sd), "sqerr": (mean - y) ** 2,
            "covered95": ((y >= lo95) & (y <= hi95)).astype(int),
            "ls": -np.log(np.maximum(M.gaussian_interval_prob(*bins, mean, sd), 1e-300)),
            "pit": randomized_pit(TB.gaussian_cdf(p, bins[0]), TB.gaussian_cdf(p, bins[1]), u),
            "n_full": -1, "max_order_obs": -1}))
    return rows, pd.concat(per, ignore_index=True)


def smm_job(name, seed):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    bins, zero = D.recorded_interval(name, y), D.recorded_zero(name, y)
    u = pit_uniforms(seed, len(y))
    rows, per, sup = [], [], None
    for arm, (loc, scale, policy) in ARMS.items():
        m, g, t_sel, t_all = fit_arm(cat, tgt, seed, loc, scale, policy, tr, va)
        pred = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
        rows.append(dict(dataset=name, method=arm, seed=seed, gamma=g, fit_seconds=t_sel,
                         tuning_seconds=t_all, n_subsets=len(m.subsets_),
                         **M.score(pred, y, bins=bins, zero=zero)))
        if sup is None:
            sup = support_stats(m, te)
        c = m.predictor_._components(m._prep(te))
        lo, hi = m.interval(te, level=0.95)
        mean = np.asarray(m.predict(te), float)
        per.append(pd.DataFrame({
            "dataset": name, "seed": seed, "method": arm, "row": np.arange(len(te)), "y": y,
            "nll": -m.predictor_._mix_logpdf(c, y), "sqerr": (mean - y) ** 2,
            "covered95": ((y >= lo) & (y <= hi)).astype(int),
            "ls": -np.log(np.maximum(M.smm_interval_prob(m, te, *bins), 1e-300)),
            "pit": randomized_pit(m.cdf(te, bins[0]), m.cdf(te, bins[1]), u),
            "n_full": sup["n_full"].to_numpy(), "max_order_obs": sup["max_order_obs"].to_numpy()}))
    return rows, pd.concat(per, ignore_index=True)


def _job(kind, name, seed):
    import experiments.ompfix  # noqa: F401
    rows, per = (base_job if kind == "base" else smm_job)(name, seed)
    tag = f"{name}_s{seed}_{kind}"
    pd.DataFrame(rows).to_csv(JOBS / f"{tag}.csv", index=False)
    per.to_parquet(JOBS / f"{tag}_rows.parquet", index=False)
    return tag, rows


def run(workers):
    JOBS.mkdir(parents=True, exist_ok=True)
    jobs = [(k, ds, s) for ds in ORDER for s in SEEDS for k in ("base", "smm")
            if not (JOBS / f"{ds}_s{s}_{k}.csv").exists()]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_job, k, ds, s) for k, ds, s in jobs]
        for f in as_completed(futs):
            tag, rows = f.result()
            print(tag, "  ".join(f"{r['method']} CRPS={r['CRPS']:.4g}" for r in rows
                                 if r["method"] in ("H-SMM", "SMM-global", "NGBoost", "CatBoost")),
                  flush=True)


def combine():
    """Per-job files -> one CSV and one per-row parquet per dataset (kernel methods are
    added afterwards by experiments/kernel_cells_bench.py merge)."""
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in ORDER:
        rows = [pd.read_csv(p) for p in sorted(JOBS.glob(f"{ds}_s*_*[a-z].csv"))]
        per = [pd.read_parquet(p) for p in sorted(JOBS.glob(f"{ds}_s*_rows.parquet"))]
        if rows:
            pd.concat(rows, ignore_index=True).to_csv(OUT / f"{ds}.csv", index=False)
            pd.concat(per, ignore_index=True).to_parquet(OUT / f"{ds}_rows.parquet", index=False)
            print(f"{ds}: {sum(len(r) for r in rows)} metric rows from {len(rows)} jobs")


def merge():
    files = sorted(OUT.glob("*.csv"))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    per = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("*_rows.parquet"))], ignore_index=True)
    Man.write_table(df, "hsmm_benchmarks")
    cols = [c for c in METRICS + ["fit_seconds"] if c in df.columns]
    summ = df.groupby(["dataset", "method"])[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    Man.write_table(summ.reset_index(), "hsmm_benchmarks_summary")
    Man.write_table(per, "hsmm_rows")
    print(f"merged {len(df)} metric rows ({df.dataset.nunique()} datasets, "
          f"{df.seed.nunique()} seeds) and {len(per)} per-row scores")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "--merge":
        merge()
    elif cmd == "combine":
        combine()
    elif cmd == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
    else:
        sys.exit(__doc__)
