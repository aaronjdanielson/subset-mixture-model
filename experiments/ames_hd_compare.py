"""
Higher-dimensional stress test: Hierarchical SMM vs competitors on ames_hd
(14 categorical features), the D-scaling question left open by the D<=6 benchmarks.

Order-restricted to k<=3 (the full 2^14-1 powerset is infeasible), 5 seeds,
re-split per seed. Runs the ablation ladder (SMM / hierarchy-only / gate-only /
full / full+gate-v2) via compare_hrsmm_variants, plus the tree/probabilistic
competitors, so we can answer: does H-SMM's distributional advantage hold, grow,
or break as the number of categorical features increases?

Writes results_manifest/ames_hd_compare.(parquet|csv).
Run:  python experiments/ames_hd_compare.py    (background)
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
from experiments import datasets as D, baselines as B, metrics as M, manifest as Man

CATS = ["ExterQual", "BsmtQual", "KitchenQual", "GarageFinish", "GarageType",
        "Foundation", "HeatingQC", "BsmtFinType1", "MasVnrType", "MSZoning",
        "BsmtExposure", "CentralAir", "HouseStyle", "SaleCondition"]
TARGET = "log_price"
SEEDS = [42, 7, 13, 99, 2024]
MAX_ORDER = 3
COMPETITORS = ["NGBoost", "CatBoost", "LightGBM", "BayesianRidge"]
DATA = ROOT / "data" / "ames_hd"


def _full():
    parts = [pd.read_csv(DATA / f)[CATS + [TARGET]] for f in ("train.csv", "val.csv", "test.csv")]
    return pd.concat(parts, ignore_index=True).dropna().reset_index(drop=True)


def run_seed(full, seed):
    tr, va, te = D.resplit(full, CATS, TARGET, seed)
    y = te[TARGET].to_numpy(float)
    ladder = compare_hrsmm_variants(
        tr, te, CATS, TARGET, val_df=va, seed=seed,
        **{**D.SMM_DEFAULTS, "max_order": MAX_ORDER, "laplace": False})
    ladder.insert(0, "dataset", "ames_hd"); ladder.insert(1, "seed", seed)
    rows = ladder.to_dict("records")
    for meth in COMPETITORS:
        p = B.run(meth, tr, va, te, CATS, TARGET)
        if p is not None:
            rows.append(dict(dataset="ames_hd", seed=seed, method=meth, **M.score(p, y)))
    return rows


def main():
    full = _full()
    print(f"ames_hd: {len(full)} rows, D={len(CATS)} categoricals, max_order={MAX_ORDER}")
    all_rows = []
    for seed in SEEDS:
        print(f"=== seed={seed} ===", flush=True)
        rows = run_seed(full, seed)
        all_rows += rows
        d = {r["method"]: r["NLL"] for r in rows}
        print("  NLL: " + "  ".join(f"{m}={d[m]:.4f}" for m in
              ["hierarchy_only", "smm", "NGBoost", "CatBoost", "LightGBM"] if m in d), flush=True)
    df = pd.DataFrame(all_rows)
    Man.append_table(df, "ames_hd_compare", keys=["dataset", "seed", "method"])
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "ames_hd_compare.csv", index=False)
    print(f"\nwrote {len(df)} rows ({df['method'].nunique()} methods x {df['seed'].nunique()} seeds)")


if __name__ == "__main__":
    main()
