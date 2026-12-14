"""
Kernel-cell subset mixtures and the categorical kernel baseline, run as parallel
(dataset, seed) jobs on the splits of experiments/hsmm_benchmarks.py.

Methods (each at the paired one-standard-error bandwidth; "-1se" = unpaired
one-standard-error rule; "-min" = CRPS-minimizing bandwidth):
  KH-SMM, KH-SMM-min                 hierarchical kernel cells (smm/kernel_smm.py)
  K-SMM-global, K-SMM-global-min     kernel cells pooled toward the root only
  LiRacine, LiRacine-min             categorical kernel conditional density
  LiRacine-Gauss, LiRacine-Gauss-min its moment-matched Gaussian diagnostic

Usage
  python experiments/kernel_cells_bench.py run [--workers 12]   -> results/tables/kernel_cells/
  python experiments/kernel_cells_bench.py merge                -> replaces these methods' rows in
                                                                   results/tables/hsmm_benchmarks/
                                                                   and rebuilds the manifest stems
"""

import sys
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tables" / "kernel_cells"
BENCH = ROOT / "results" / "tables" / "hsmm_benchmarks"
SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]
ORDER = ["diamonds", "nba", "ames_housing", "bike_sharing", "forest_fires", "student_performance"]
RULES = (("paired", ""), ("1se", "-1se"), ("min", "-min"))
NEW = [b + suf for b in ("KH-SMM", "K-SMM-global", "LiRacine", "LiRacine-Gauss")
       for _, suf in RULES]


def job(name, seed):
    import experiments.ompfix  # noqa: F401
    import numpy as np
    import pandas as pd
    from experiments import datasets as D, kernel_baseline as KB
    from experiments.hsmm_benchmarks import pit_uniforms, randomized_pit
    from smm.kernel_smm import KernelSMM

    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    bins, zero = D.recorded_interval(name, y), D.recorded_zero(name, y)
    u = pit_uniforms(seed, len(y))
    rows, per = [], []
    t0 = time.perf_counter()
    for meth, res in KB.run(tr, va, te, cat, tgt, bins=bins, zero=zero).items():
        rows.append(dict(dataset=name, method=meth, seed=seed, gamma=np.nan, **res))
    lr = KB.LiRacine(cat, tgt).fit(tr)                       # paired rule (default)
    F_lo, F_hi = lr.cdf_at(te, bins[0]), lr.cdf_at(te, bins[1])
    per.append(pd.DataFrame({"dataset": name, "seed": seed, "method": "LiRacine",
                             "row": np.arange(len(te)), "y": y, "nll": np.nan,
                             "sqerr": (lr.predict_mean(te) - y) ** 2, "covered95": np.nan,
                             "ls": -np.log(np.maximum(F_hi - F_lo, 1e-300)),
                             "pit": randomized_pit(F_lo, F_hi, u),
                             "n_full": -1, "max_order_obs": -1}))

    cache = None
    for hier, base in ((True, "KH-SMM"), (False, "K-SMM-global")):
        m = KernelSMM(cat, tgt, hierarchical=hier, seed=seed).fit(tr, va, cache=cache)
        cache = m.cache_
        for which, suffix in RULES:
            m.use(which)
            metrics, r = m.score(te, bins=bins, zero=zero)
            meth = base + suffix
            rows.append(dict(dataset=name, method=meth, seed=seed, gamma=m.gamma_,
                             kc_h_mult=m.h_mult_, fit_seconds=m.fit_seconds_, **metrics))
            pit = (randomized_pit(m.cdf_at(te, bins[0]), m.cdf_at(te, bins[1]), u)
                   if suffix == "" else np.nan)
            per.append(pd.DataFrame({"dataset": name, "seed": seed, "method": meth,
                                     "row": np.arange(len(te)), "y": y, "nll": r["nll"],
                                     "sqerr": r["sqerr"], "covered95": r["covered95"],
                                     "ls": r["ls"], "pit": pit,
                                     "n_full": -1, "max_order_obs": -1}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}_s{seed}.csv", index=False)
    pd.concat(per, ignore_index=True).to_parquet(OUT / f"{name}_s{seed}_rows.parquet", index=False)
    return name, seed, time.perf_counter() - t0, {r["method"]: (r["NLL"], r["CRPS"]) for r in rows}


def run(workers):
    jobs = [(ds, s) for ds in ORDER for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(job, ds, s) for ds, s in jobs]
        for f in as_completed(futs):
            name, seed, dt, res = f.result()
            print(f"{name} seed={seed} ({dt:.0f}s): " + "  ".join(
                f"{k} {v[0]:.3f}/{v[1]:.4g}" for k, v in res.items()
                if not k.endswith(("-min", "-1se"))),
                flush=True)


def merge():
    import pandas as pd
    from experiments import hsmm_benchmarks as HB
    for ds in ORDER:
        parts = sorted(OUT.glob(f"{ds}_s*[0-9].csv"))
        if not parts:
            continue
        new = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
        new_per = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob(f"{ds}_s*_rows.parquet"))],
                            ignore_index=True)
        old = pd.read_csv(BENCH / f"{ds}.csv")
        old_per = pd.read_parquet(BENCH / f"{ds}_rows.parquet")
        old = old[~old.method.isin(NEW)]; old_per = old_per[~old_per.method.isin(NEW)]
        pd.concat([old, new], ignore_index=True).to_csv(BENCH / f"{ds}.csv", index=False)
        pd.concat([old_per, new_per], ignore_index=True).to_parquet(
            BENCH / f"{ds}_rows.parquet", index=False)
        print(f"{ds}: {len(new)} rows from {len(parts)} seeds")
    HB.merge()


if __name__ == "__main__":
    if sys.argv[1] == "merge":
        merge()
    else:
        w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
        run(w)
