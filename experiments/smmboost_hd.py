"""SMMBoost on ames_hd (D=14): the paper-consistent probabilistic head + calibration.

Extension IV prescribes, for the probabilistic SMMBoost head,
    Y | x ~ t_{nu(x)}( f_B(x),  sigma_B^2(x) ),
with sigma_B^2(x) "estimated from residual cells using the SMM cell machinery" --
i.e. an *exact* Student-t mixture predictive fit to the boosting residuals, shifted
by the boosted mean f_B(x). That is NOT the global residual-Gaussian heuristic the
paper criticizes in CatBoost/LightGBM; it is adaptive per-cell and exact.

This script fits SMMBoost (order-2 base learners, cross-fitted, early-stopped on the
validation residual RMSE), then two residual heads on held-out validation residuals:
  head="gauss"  -- global Gaussian N(f_B, sigma^2), sigma = val residual std  (heuristic)
  head="smm"    -- exact SMM residual predictive (Extension IV)               (paper-consistent)
It reports RMSE, NLL, CRPS, and a reliability curve (empirical coverage at nominal
50/80/90/95 + PIT mean/std) over five seeds, and writes results_manifest/smmboost_hd.

Run:  python experiments/smmboost_hd.py    (background)
"""
import sys
import pathlib

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, manifest as Man
from experiments.fast_smmboost import fast_boost_mean

CATS = ["ExterQual", "BsmtQual", "KitchenQual", "GarageFinish", "GarageType",
        "Foundation", "HeatingQC", "BsmtFinType1", "MasVnrType", "MSZoning",
        "BsmtExposure", "CentralAir", "HouseStyle", "SaleCondition"]
TARGET = "log_price"
SEEDS = [42, 7, 13, 99, 2024]
# `--fast`: cached-partition boosting (experiments/fast_smmboost.py), ~3x faster at
# this D=14 / |S|=105 scale, numerically identical to reported precision.
FAST = "--fast" in sys.argv
LEVELS = [0.50, 0.80, 0.90, 0.95]
DATA = ROOT / "data" / "ames_hd"


def _full():
    parts = [pd.read_csv(DATA / f)[CATS + [TARGET]] for f in ("train.csv", "val.csv", "test.csv")]
    return pd.concat(parts, ignore_index=True).dropna().reset_index(drop=True)


def boost_mean(tr, va, te, base_k=2, n_stages=60, lr=0.2, patience=8, seed=0):
    """Stagewise additive SMM boosting of the mean; early-stop on val residual RMSE."""
    y = tr[TARGET].to_numpy(float); yva = va[TARGET].to_numpy(float)
    mu0 = float(y.mean())
    f_tr = np.full(len(tr), mu0); f_va = np.full(len(va), mu0); f_te = np.full(len(te), mu0)
    best = (np.inf, f_va.copy(), f_te.copy()); bad = 0
    for _ in range(n_stages):
        st = tr.copy(); st[TARGET] = y - f_tr
        m = SMM(CATS, TARGET, max_order=base_k, laplace=False, cross_fit=True,
                epochs=120, seed=seed).fit(st)
        f_tr += lr * m.predict(tr); f_va += lr * m.predict(va); f_te += lr * m.predict(te)
        vr = float(np.sqrt(np.mean((yva - f_va) ** 2)))
        if vr < best[0] - 1e-6:
            best = (vr, f_va.copy(), f_te.copy()); bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best[1], best[2]                      # f_va_best, f_te_best


def score_row(seed, head, y_te, f_te, cov, nll, crps, pit_m, pit_s, rmse):
    row = dict(dataset="ames_hd", seed=seed, method=f"SMMBoost-{head}",
               RMSE=rmse, NLL=nll, CRPS=crps, PIT_mean=pit_m, PIT_std=pit_s)
    for L, c in zip(LEVELS, cov):
        row[f"cov{int(L*100)}"] = c
    return row


def run_seed(full, seed, base_k=2):
    tr, va, te = D.resplit(full, CATS, TARGET, seed)
    y_va = va[TARGET].to_numpy(float); y_te = te[TARGET].to_numpy(float)
    f_va, f_te = (fast_boost_mean(tr, va, te, CATS, TARGET, base_k, seed=seed) if FAST
                  else boost_mean(tr, va, te, base_k=base_k, seed=seed))
    eps_va = y_va - f_va; eps_te = y_te - f_te
    rmse = float(np.sqrt(np.mean((y_te - f_te) ** 2)))
    rows = []

    # head="gauss": global residual-Gaussian (heuristic baseline)
    sig = float(np.std(eps_va)) or 1e-3
    z = eps_te / sig
    cov = [float(np.mean(np.abs(z) <= norm.ppf(0.5 + L / 2))) for L in LEVELS]
    nll = float(-norm.logpdf(y_te, f_te, sig).mean())
    crps = float(np.mean(sig * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))))
    pit = norm.cdf(z)
    rows.append(score_row(seed, "gauss", y_te, f_te, cov, nll, crps,
                          float(pit.mean()), float(pit.std()), rmse))

    # head="smm": exact SMM residual predictive (paper-consistent, Extension IV)
    va_r = va.copy(); va_r[TARGET] = eps_va
    te_r = te.copy(); te_r[TARGET] = eps_te
    rsmm = SMM(CATS, TARGET, max_order=2, laplace=False, cross_fit=True,
               epochs=200, seed=seed).fit(va_r)
    cov = []
    for L in LEVELS:
        lo, hi = rsmm.interval(te_r, level=L)
        cov.append(float(np.mean((eps_te >= lo) & (eps_te <= hi))))
    nll = float(rsmm.nll(te_r, eps_te)); crps = float(rsmm.crps(te_r, eps_te))
    pit = rsmm.pit(te_r, eps_te)
    rows.append(score_row(seed, "smm", y_te, f_te, cov, nll, crps,
                          float(np.mean(pit)), float(np.std(pit)), rmse))
    return rows


def main():
    full = _full()
    print(f"ames_hd: {len(full)} rows, D={len(CATS)} categoricals; SMMBoost order-2, 5 seeds")
    all_rows = []
    for seed in SEEDS:
        rows = run_seed(full, seed)
        all_rows += rows
        d = {r["method"]: r for r in rows}
        print(f"  seed={seed}: "
              + "  ".join(f"{h} NLL={d['SMMBoost-'+h]['NLL']:+.4f} cov95={d['SMMBoost-'+h]['cov95']:.3f}"
                          for h in ("gauss", "smm")), flush=True)
    df = pd.DataFrame(all_rows)
    Man.append_table(df, "smmboost_hd", keys=["dataset", "seed", "method"])
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "smmboost_hd.csv", index=False)

    print("\n=== SMMBoost on ames_hd (D=14), mean over 5 seeds ===")
    for h in ("gauss", "smm"):
        g = df[df.method == f"SMMBoost-{h}"].mean(numeric_only=True)
        tag = "global-Gaussian (heuristic) " if h == "gauss" else "exact SMM residual (paper) "
        print(f"  {tag}: RMSE={g.RMSE:.4f}  NLL={g.NLL:+.4f}  CRPS={g.CRPS:.4f}  "
              f"cov[50/80/90/95]={g.cov50:.3f}/{g.cov80:.3f}/{g.cov90:.3f}/{g.cov95:.3f}  "
              f"PIT={g.PIT_mean:.3f}±{g.PIT_std:.3f}")
    print("  (targets: cov 0.50/0.80/0.90/0.95, PIT 0.500±0.289)")


if __name__ == "__main__":
    main()
