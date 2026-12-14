"""
Multi-seed HRSMM vs SMM vs competitors (reviewer-style robustness for the
hierarchical / reliability-gated extension).

Same protocol as run_multiseed.py: 5 seeds, `splits_for_seed` (NBA fixed temporal
split; other datasets re-split per seed), full baseline registry, SMM and HRSMM
scored by the exact Student-t mixture. HRSMM is the full model (hierarchical cells
+ reliability gate) with the order-growth gamma selected per (dataset, seed) by
validation NLL -- the honest, tune-on-val protocol.

Writes results_manifest/hrsmm_multiseed.(parquet|csv) and
      results_manifest/hrsmm_multiseed_summary.(parquet|csv).
Run:  python experiments/hrsmm_multiseed.py     (long; background)
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch)
from smm import SMM, HRSMM, HierarchicalCellConfig, ReliabilityGateConfig
experiments.ompfix.pin_torch()
from experiments import datasets as D, baselines as B, metrics as M, manifest as Man

SEEDS = [42, 7, 13, 99, 2024]
GAMMAS = [0.0, 0.5, 1.0]
METRICS = ["RMSE", "MAE", "NLL", "CRPS", "Cov95", "IS95", "Width"]
GATE = ReliabilityGateConfig(enabled=True)


def _mix(m, te):
    return M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)


def run_seed(name, seed):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].values; yva = va[tgt].values
    rows = []

    # competitors
    for meth in B.REGISTRY:
        p = B.run(meth, tr, va, te, cat, tgt)
        if p is not None:
            rows.append(dict(dataset=name, method=meth, seed=seed, gamma=np.nan, **M.score(p, y)))

    # SMM (default full powerset, exact mixture)
    base = SMM(cat, tgt, **{**D.SMM_DEFAULTS, "mode": "nig", "cross_fit": True,
                            "laplace": False, "seed": seed}).fit(tr, va)
    rows.append(dict(dataset=name, method="SMM", seed=seed, gamma=np.nan, **M.score(_mix(base, te), y)))

    # HRSMM-full: hierarchical cells + reliability gate; gamma selected by val NLL
    best, best_v, best_g = None, np.inf, None
    for g in GAMMAS:
        h = HRSMM(cat, tgt, **{**D.SMM_DEFAULTS, "cross_fit": True, "laplace": False, "seed": seed},
                  hierarchy=HierarchicalCellConfig(order_gamma=g), gate=GATE).fit(tr, va)
        v = h.nll(va, yva)
        if v < best_v:
            best_v, best, best_g = v, h, g
    rows.append(dict(dataset=name, method="HRSMM", seed=seed, gamma=best_g, **M.score(_mix(best, te), y)))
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
            hr = next(r for r in rows if r["method"] == "HRSMM")
            sm = next(r for r in rows if r["method"] == "SMM")
            print(f"  SMM   NLL={sm['NLL']:.4f} RMSE={sm['RMSE']:.3f}\n"
                  f"  HRSMM NLL={hr['NLL']:.4f} RMSE={hr['RMSE']:.3f} (g={hr['gamma']})", flush=True)

    if not all_rows:
        print("no data processed."); return
    Man.append_table(all_rows, "hrsmm_multiseed", keys=["dataset", "method", "seed"])

    df = pd.DataFrame(all_rows)
    summ = df.groupby(["dataset", "method"])[METRICS].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    Man.write_table(summ, "hrsmm_multiseed_summary")
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "hrsmm_multiseed.csv", index=False)
    print(f"\nwrote {len(all_rows)} rows ({df['method'].nunique()} methods x "
          f"{df['seed'].nunique()} seeds) to {Man.MANIFEST}")


if __name__ == "__main__":
    main()
