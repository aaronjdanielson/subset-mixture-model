"""
Multi-seed robustness: all 9 methods x 5 seeds x all datasets -> manifest.

Addresses reviewer concern #3/#6: the multi-seed table now includes CatBoost and
MAPIE-CatBoost (was 7 methods) and reports mean +/- std for the full probabilistic
metric set NLL / CRPS / IS95 / Cov95 / Width (was RMSE/Cov only), with SMM scored
by the exact Student-t mixture. NBA uses its fixed temporal split (only SMM init
varies); other datasets are re-split per seed.

Writes results_manifest/metrics_multiseed.(parquet|csv) and
results_manifest/metrics_multiseed_summary.(parquet|csv).

Run:  python experiments/run_multiseed.py     (long; run via run_all.sh / background)
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch)
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, baselines as B, metrics as M, manifest as Man

SEEDS = [42, 7, 13, 99, 2024]
METRICS = ["RMSE", "MAE", "NLL", "CRPS", "Cov95", "IS95", "Width"]


def run_seed(name, seed):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].values
    rows = []
    for meth in B.REGISTRY:
        p = B.run(meth, tr, va, te, cat, tgt)
        if p is not None:
            rows.append(dict(dataset=name, method=meth, seed=seed, **M.score(p, y)))
    kw = {**D.SMM_DEFAULTS, "mode": "nig", "cross_fit": True, "seed": seed}
    m = SMM(cat, tgt, **kw).fit(tr, va)
    pred = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
    rows.append(dict(dataset=name, method="SMM", seed=seed, **M.score(pred, y)))
    return rows


def main():
    all_rows = []
    for name in D.DATASETS:
        if not D.available(name):
            print(f"skip {name}: no data"); continue
        for seed in SEEDS:
            print(f"=== {name} seed={seed} ===", flush=True)
            rows = run_seed(name, seed)
            all_rows += rows
            smm = next(r for r in rows if r["method"] == "SMM")
            print(f"  SMM RMSE={smm['RMSE']:.4f} NLL={smm['NLL']:.4f} "
                  f"CRPS={smm['CRPS']:.4f} Cov95={smm['Cov95']:.3f}")

    if not all_rows:
        print("no data processed."); return
    Man.append_table(all_rows, "metrics_multiseed", keys=["dataset", "method", "seed"])

    df = pd.DataFrame(all_rows)
    summ = df.groupby(["dataset", "method"])[METRICS].agg(["mean", "std"])
    summ.columns = [f"{m}_{stat}" for m, stat in summ.columns]
    summ = summ.reset_index()
    Man.write_table(summ, "metrics_multiseed_summary")

    # legacy convenience view
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "multiseed_results.csv", index=False)
    summ.to_csv(ROOT / "results" / "tables" / "multiseed_summary.csv", index=False)
    print(f"\nwrote {len(all_rows)} rows across {df['method'].nunique()} methods "
          f"x {df['seed'].nunique()} seeds to {Man.MANIFEST}")


if __name__ == "__main__":
    main()
