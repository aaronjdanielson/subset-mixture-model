"""
HRSMM ablation: is the performance from hierarchy, gating, or their interaction?

Runs the ablation ladder
    SMM  <  hierarchy-only  <  gate-only  <  full (gate v1)  <  full + gate v2
over all datasets x 5 seeds (same `splits_for_seed` protocol as run_multiseed),
with the order-growth gamma validation-selected per variant. This isolates the
contribution of each mechanism so the paper can state *why* HRSMM works.

Writes results_manifest/hrsmm_ablation.(parquet|csv) and
      results_manifest/hrsmm_ablation_summary.(parquet|csv).
Run:  python experiments/hrsmm_ablation.py     (long; background)
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import compare_hrsmm_variants
experiments.ompfix.pin_torch()
from experiments import datasets as D, manifest as Man

SEEDS = [42, 7, 13, 99, 2024]
METRICS = ["RMSE", "NLL", "CRPS", "Cov95", "IS95", "Width", "N_eff"]


def main():
    all_rows = []
    for name in D.DATASETS:
        if not D.available(name):
            print(f"skip {name}: no data"); continue
        cat, tgt = D.DATASETS[name]["cat_cols"], D.DATASETS[name]["target"]
        for seed in SEEDS:
            print(f"=== {name} seed={seed} ===", flush=True)
            tr, va, te = D.splits_for_seed(name, seed)
            out = compare_hrsmm_variants(
                tr, te, cat, tgt, val_df=va, seed=seed,
                **{**D.SMM_DEFAULTS, "laplace": False})
            out.insert(0, "dataset", name); out.insert(1, "seed", seed)
            all_rows.append(out)
            piv = out.set_index("method")["NLL"]
            print("  NLL: " + "  ".join(f"{m}={piv[m]:.4f}" for m in piv.index), flush=True)

    if not all_rows:
        print("no data processed."); return
    df = pd.concat(all_rows, ignore_index=True)
    Man.append_table(df, "hrsmm_ablation", keys=["dataset", "seed", "method"])
    summ = df.groupby(["dataset", "method"])[METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    Man.write_table(summ.reset_index(), "hrsmm_ablation_summary")
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "hrsmm_ablation.csv", index=False)
    print(f"\nwrote {len(df)} rows ({df['method'].nunique()} variants x "
          f"{df['seed'].nunique()} seeds x {df['dataset'].nunique()} datasets)")


if __name__ == "__main__":
    main()
