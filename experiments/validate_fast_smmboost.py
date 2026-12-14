"""Validate the cached fast SMMBoost reproduces the stock boosting loop, and time it.

Compares stock boost_mean (fresh SMM().fit per stage) vs fast_boost_mean (cached
partition) on the boosted-mean predictions f_va/f_te, then scores both through the
exact residual-SMM head so the reported NLL/RMSE/Cov95 are directly comparable.
"""
import sys, pathlib, time

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M
from experiments.smmboost_benchmarks import boost_mean as stock_boost
from experiments.fast_smmboost import fast_boost_mean

AMES_HD_CATS = ["ExterQual", "BsmtQual", "KitchenQual", "GarageFinish", "GarageType",
                "Foundation", "HeatingQC", "BsmtFinType1", "MasVnrType", "MSZoning",
                "BsmtExposure", "CentralAir", "HouseStyle", "SaleCondition"]


def load(name):
    if name == "ames_hd":
        full = pd.concat([pd.read_csv(ROOT / "data" / "ames_hd" / f)
                          for f in ("train.csv", "val.csv", "test.csv")], ignore_index=True)
        return D.resplit(full, AMES_HD_CATS, "log_price", 42), AMES_HD_CATS, "log_price"
    (tr, va, te) = D.splits_for_seed(name, 42)
    return (tr, va, te), D.DATASETS[name]["cat_cols"], D.DATASETS[name]["target"]


def head_scores(tr, va, te, cat, tgt, f_va, f_te, seed=42):
    y_va = va[tgt].to_numpy(float); y_te = te[tgt].to_numpy(float)
    va_r = va.copy(); va_r[tgt] = y_va - f_va
    te_r = te.copy(); te_r[tgt] = y_te - f_te
    rsmm = SMM(cat, tgt, max_order=2, laplace=False, cross_fit=True, epochs=200, seed=seed).fit(va_r)
    pred = M.Predictive(mean=rsmm.predict(te_r), kind=M.KIND_MIXTURE, smm=rsmm, df=te_r)
    return M.score(pred, y_te - f_te)


for name in ["ames_housing", "ames_hd", "diamonds"]:
    (tr, va, te), cat, tgt = load(name)
    t0 = time.time(); sv, stq = stock_boost(tr, va, te, cat, tgt, 2, seed=42); t_stock = time.time() - t0
    t0 = time.time(); fv, ftq = fast_boost_mean(tr, va, te, cat, tgt, 2, seed=42); t_fast = time.time() - t0
    dva = float(np.max(np.abs(sv - fv))); dte = float(np.max(np.abs(stq - ftq)))
    s_stock = head_scores(tr, va, te, cat, tgt, sv, stq)
    s_fast = head_scores(tr, va, te, cat, tgt, fv, ftq)
    print(f"\n[{name}]  stock={t_stock:5.1f}s  fast={t_fast:5.1f}s  speedup={t_stock/max(t_fast,1e-9):4.1f}x")
    print(f"   max|Δf_va|={dva:.2e}  max|Δf_te|={dte:.2e}")
    print(f"   stock: NLL={s_stock['NLL']:+.5f} RMSE={s_stock['RMSE']:.5f} Cov95={s_stock['Cov95']:.4f}")
    print(f"   fast : NLL={s_fast['NLL']:+.5f} RMSE={s_fast['RMSE']:.5f} Cov95={s_fast['Cov95']:.4f}"
          f"   (ΔNLL={s_fast['NLL']-s_stock['NLL']:+.2e}, ΔRMSE={s_fast['RMSE']-s_stock['RMSE']:+.2e})")
