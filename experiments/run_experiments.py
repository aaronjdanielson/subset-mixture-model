"""
Main single-seed benchmark: all methods on all datasets -> results manifest.

Rewritten onto the manifest-first foundation (datasets/baselines/metrics/manifest)
and the SMM 0.2 API (cross-fit + NIG/Student-t, exact mixture scoring). Writes:

  results_manifest/metrics.(parquet|csv)             per (dataset, method) metrics
  results_manifest/weights.(parquet|csv)             per (dataset, subset) SMM weight
  results_manifest/weight_diagnostics.(parquet|csv)  per dataset H / N_eff / HHI / M_k
  results_manifest/order_mass_ci.(parquet|csv)       per (dataset, order) M_k + 95% band
  results/tables/results_summary.csv                 legacy view for convenience

Run:  python experiments/run_experiments.py         (from repo root, or via run_all.sh)
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch — macOS libomp)
from smm import SMM, weight_diagnostics
experiments.ompfix.pin_torch()  # single-threaded torch (avoid libomp deadlock)
from experiments import datasets as D, baselines as B, metrics as M, manifest as Man

SEED = 42

# SMM variants reported in the main table (clean labels per refinement #4).
SMM_VARIANTS = {
    "SMM": dict(mode="nig", cross_fit=True),                       # cross-fit + Student-t
    "SMM-Gaussian-plugin": dict(mode="plugin", cross_fit=False),   # first-version ablation
}


def fit_smm(train, val, cat_cols, target, mode, cross_fit):
    kw = {k: v for k, v in D.SMM_DEFAULTS.items()}
    kw.update(mode=mode, cross_fit=cross_fit, seed=SEED)
    return SMM(cat_cols, target, **kw).fit(train, val)


def run_dataset(name):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.load_splits(name)
    y = te[tgt].values
    metric_rows, weight_rows, diag_rows, order_rows = [], [], [], []

    # --- baselines ---
    for meth in B.REGISTRY:
        pred = B.run(meth, tr, va, te, cat, tgt)
        if pred is None:
            continue
        metric_rows.append(dict(dataset=name, method=meth, seed=SEED, split="test",
                                **M.score(pred, y)))

    # --- SMM (default) + plug-in ablation ---
    for label, kw in SMM_VARIANTS.items():
        m = fit_smm(tr, va, cat, tgt, **kw)
        pred = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
        metric_rows.append(dict(dataset=name, method=label, seed=SEED, split="test",
                                **M.score(pred, y)))
        if label == "SMM":
            # Point weights + 95% Laplace posterior bands (weight_intervals).
            wi = m.weight_intervals(level=0.95)
            band = {tuple(s): (float(lo), float(hi))
                    for s, lo, hi in zip(wi["subset"], wi["lo"], wi["hi"])}
            for s, w in zip(m.subsets_, m.weight_vector_.tolist()):
                lo, hi = band.get(tuple(s), (float("nan"), float("nan")))
                weight_rows.append(dict(dataset=name, seed=SEED, subset="|".join(s),
                                        order=len(s), weight=float(w), lo=lo, hi=hi))
            d = weight_diagnostics(m.subsets_, m.weight_vector_)
            diag_rows.append(dict(dataset=name, seed=SEED, H=d["H"], N_eff=d["N_eff"],
                                  HHI=d["HHI"], max_H=d["max_H"],
                                  **{f"M{k}": v for k, v in d["order_mass"].items()}))
            # Per-order predictive mass M_k + 95% Laplace posterior bands.
            for _, r in m.order_mass_intervals(level=0.95).iterrows():
                order_rows.append(dict(dataset=name, seed=SEED, order=int(r["order"]),
                                       M_k=float(r["M_k"]), lo=float(r["lo"]), hi=float(r["hi"])))
    return metric_rows, weight_rows, diag_rows, order_rows


def main(only=None):
    all_metrics, all_weights, all_diag, all_order = [], [], [], []
    for name in D.DATASETS:
        if only and name != only:
            continue
        if not D.available(name):
            print(f"skip {name}: data not found (run experiments/download_data.py)")
            continue
        print(f"=== {name} ===", flush=True)
        mrows, wrows, drows, orows = run_dataset(name)
        all_metrics += mrows; all_weights += wrows; all_diag += drows; all_order += orows
        smm = next(r for r in mrows if r["method"] == "SMM")
        print(f"  SMM  RMSE={smm['RMSE']:.4f}  NLL={smm['NLL']:.4f}  "
              f"CRPS={smm['CRPS']:.4f}  Cov95={smm['Cov95']:.3f}  IS95={smm['IS95']:.4f}")

    if not all_metrics:
        print("no datasets processed."); return

    Man.append_table(all_metrics, "metrics", keys=["dataset", "method", "seed", "split"])
    Man.append_table(all_weights, "weights", keys=["dataset", "seed", "subset"])
    Man.append_table(all_diag, "weight_diagnostics", keys=["dataset", "seed"])
    Man.append_table(all_order, "order_mass_ci", keys=["dataset", "seed", "order"])

    # legacy convenience view
    cols = ["dataset", "method", "RMSE", "MAE", "NLL", "CRPS", "Cov95", "IS95", "Width", "kind"]
    summary = pd.DataFrame(all_metrics)[cols]
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    summary.to_csv(ROOT / "results" / "tables" / "results_summary.csv", index=False)
    print(f"\nwrote {len(all_metrics)} metric rows, {len(all_weights)} weights, "
          f"{len(all_diag)} diagnostics, {len(all_order)} order-mass bands to {Man.MANIFEST}")


if __name__ == "__main__":
    only = sys.argv[1] if len(sys.argv) > 1 else None
    main(only=only)
