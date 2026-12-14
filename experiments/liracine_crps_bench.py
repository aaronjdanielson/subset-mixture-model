"""
Categorical kernel conditional density with bandwidths selected for the predictive
distribution (experiments/kernel_baseline.LiRacineCRPS), on the splits of
experiments/hsmm_benchmarks.py. Methods: LiRacine-CRPS (paired one-standard-error rule
for h, lambda minimizing validation CRPS at each h) and LiRacine-CRPS-min (minimizer).

Usage
  python experiments/liracine_crps_bench.py run [--workers 8]  -> results/tables/liracine_crps/
  python experiments/liracine_crps_bench.py merge              -> replaces these methods' rows in
                                                                  results/tables/hsmm_benchmarks/
                                                                  and rebuilds the manifest stems
"""
import sys
import time
import pathlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tables" / "liracine_crps"
BENCH = ROOT / "results" / "tables" / "hsmm_benchmarks"
SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]
ORDER = ["diamonds", "nba", "ames_housing", "bike_sharing", "forest_fires", "student_performance"]
NEW = ["LiRacine-CRPS", "LiRacine-CRPS-min"]


def job(name, seed):
    import experiments.ompfix  # noqa: F401
    import numpy as np
    import pandas as pd
    from experiments import datasets as D, kernel_baseline as KB
    from experiments.hsmm_benchmarks import pit_uniforms, randomized_pit
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    bins, zero = D.recorded_interval(name, y), D.recorded_zero(name, y)
    u = pit_uniforms(seed, len(y))
    t0 = time.perf_counter()
    m = KB.LiRacineCRPS(cat, tgt).fit(tr, va)
    h0 = 1.06 * m.y_.std() * len(m.y_) ** (-0.2)
    rows, per = [], []
    for which, meth in (("paired", "LiRacine-CRPS"), ("min", "LiRacine-CRPS-min")):
        m.use_crps(which)
        dens, _ = m.score(te, bins=bins, zero=zero)
        rows.append(dict(dataset=name, method=meth, seed=seed, gamma=np.nan,
                         lr_lambda=" ".join(f"{v:.3f}" for v in m.lam_), lr_h=m.h_,
                         lr_h_mult=float(m.h_ / h0), fit_seconds=m.fit_seconds_, **dens))
        F_lo, F_hi = m.cdf_at(te, bins[0]), m.cdf_at(te, bins[1])
        per.append(pd.DataFrame({"dataset": name, "seed": seed, "method": meth,
                                 "row": np.arange(len(te)), "y": y, "nll": np.nan,
                                 "sqerr": (m.predict_mean(te) - y) ** 2, "covered95": np.nan,
                                 "ls": -np.log(np.maximum(F_hi - F_lo, 1e-300)),
                                 "pit": randomized_pit(F_lo, F_hi, u),
                                 "n_full": -1, "max_order_obs": -1}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / f"{name}_s{seed}.csv", index=False)
    pd.concat(per, ignore_index=True).to_parquet(OUT / f"{name}_s{seed}_rows.parquet", index=False)
    return name, seed, time.perf_counter() - t0, {r["method"]: (r["CRPS"], r["LS"]) for r in rows}


def run(workers):
    jobs = [(ds, s) for ds in ORDER for s in SEEDS if not (OUT / f"{ds}_s{s}.csv").exists()]
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = [ex.submit(job, ds, s) for ds, s in jobs]
        for f in as_completed(futs):
            try:
                name, seed, dt, res = f.result()
                print(f"{name} seed={seed} ({dt:.0f}s): " + "  ".join(
                    f"{k} {v[0]:.4g}/{v[1]:.3f}" for k, v in res.items()), flush=True)
            except Exception as e:
                print(f"job failed: {e!r}", flush=True)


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
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 8)
