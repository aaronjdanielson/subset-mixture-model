"""
Predictive-uncertainty analysis for SMM:
  (a) the four-part variance decomposition (within-cell noise A, cell-estimation
      B, resolution disagreement C, weight uncertainty D), averaged over the test
      set, for every dataset; and
  (b) sparsity-stratified calibration on NBA Attendance (reviewer #4): coverage,
      interval score, and width binned by per-example cell support, showing the
      conjugate cells stay calibrated even in the sparsest high-order regions.

Per-example support is the weight-weighted harmonic mean of matched cell sizes,
n_eff(x) = 1 / sum_s tilde_pi_s(x) / n_{s,c(x)}.

Writes results_manifest/uncertainty.(parquet|csv) and calibration_strata.(...).
"""

import sys
import pathlib

import numpy as np
import pandas as pd
import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man

SEED = 42


def fit(ds):
    cat, tgt = D.DATASETS[ds]["cat_cols"], D.DATASETS[ds]["target"]
    tr, va, te = D.load_splits(ds)
    m = SMM(cat, tgt, **{**D.SMM_DEFAULTS, "seed": SEED}).fit(tr, va)
    return m, te, tgt, cat


def four_part(m, te):
    comp = m.predictor_.predictive_variance(te, sigma_pi=m.sigma_pi_, return_components=True)
    out = {k: float(np.mean(comp[k])) for k in ("A", "B", "C", "D")}
    out["total"] = float(np.mean(comp["total"]))
    return out


def support(m, te, cat):
    sm = m.predictor_.subset_maker
    c = sm.batch_components(torch.tensor(te[cat].to_numpy()))
    mask = c["mask"].numpy(); n = c["n"].numpy()
    pi = m.weight_vector_.numpy()[None, :] * mask
    Z = pi.sum(1, keepdims=True)
    tilde = pi / np.where(Z > 0, Z, 1.0)
    inv = np.where(n > 0, tilde / np.maximum(n, 1.0), 0.0).sum(1)
    return np.where(inv > 0, 1.0 / inv, 1e9)


def main():
    urows = []
    for ds in D.DATASETS:
        if not D.available(ds):
            continue
        m, te, tgt, cat = fit(ds)
        y = te[tgt].values
        fp = four_part(m, te); fp["dataset"] = ds
        urows.append(fp)
        print(f"{ds:20s} A={fp['A']:.4g} B={fp['B']:.4g} C={fp['C']:.4g} "
              f"D={fp['D']:.4g} total={fp['total']:.4g}", flush=True)
        if ds == "nba":
            sup = support(m, te, cat)
            lo, hi = m.interval(te, 0.95)
            strata = M.stratified_by_support(y, m.predict(te), lo, hi, sup)
            for s in strata:
                s["dataset"] = "nba"
            Man.append_table(strata, "calibration_strata", keys=["dataset", "support_bin"])
            print("  NBA calibration by cell support:",
                  [(s["support_bin"], s.get("count"), round(s.get("Cov95", float("nan")), 3))
                   for s in strata])
    Man.append_table(urows, "uncertainty", keys=["dataset"])
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(urows).to_csv(ROOT / "results" / "tables" / "uncertainty.csv", index=False)
    print(f"\nwrote {len(urows)} uncertainty rows")


if __name__ == "__main__":
    main()
