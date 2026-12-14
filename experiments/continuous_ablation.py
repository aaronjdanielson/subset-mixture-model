"""
Continuous-feature ablation (reviewer #2): quantify the cost of discretizing
continuous features, and evaluate a hybrid SMM+residual model, on a genuinely
mixed-type dataset (Diamonds: categorical cut/color/clarity + continuous
carat/depth/table, target log price; carat dominates, so continuous features
matter a lot).

Settings:
  SMM cat-only            SMM on the categorical features (the paper's setting)
  SMM binned(B=4/8/16)    continuous quantile-binned into B levels, added as categoricals
  LightGBM cat-only       trees on categoricals only (fair comparison)
  LightGBM all-features    trees on cat + continuous (real-world upper benchmark)
  CatBoost all-features    trees on cat (native) + continuous
  Hybrid SMM+residual      SMM on categoricals + LightGBM on continuous residuals

Writes results_manifest/continuous.(parquet|csv).
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
import lightgbm as lgb
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import metrics as M, manifest as Man

CAT = ["cut", "color", "clarity"]
CONT = ["carat", "depth", "table"]
TGT = "log_price"
DATA = ROOT / "data" / "diamonds_mixed"


def load():
    return (pd.read_csv(DATA / f)[CAT + CONT + [TGT]] for f in
            ("train.csv", "val.csv", "test.csv"))


def bin_continuous(tr, va, te, B):
    trb, vab, teb = tr.copy(), va.copy(), te.copy()
    feats = CAT + [f"{c}_bin" for c in CONT]
    for c in CONT:
        edges = np.unique(np.quantile(tr[c], np.linspace(0, 1, B + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        for d in (trb, vab, teb):
            d[f"{c}_bin"] = pd.cut(d[c], bins=edges, labels=False,
                                   include_lowest=True).fillna(0).astype(int)
    return trb, vab, teb, feats


def smm_pred(feats, tr, va, te):
    m = SMM(feats, TGT, mode="nig", cross_fit=True, kappa0=1.0, epochs=300, seed=42).fit(tr, va)
    return M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te), m


def lgbm_pred(tr, te, feats):
    m = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, random_state=42,
                          verbose=-1).fit(tr[feats], tr[TGT])
    yhat = m.predict(te[feats])
    resid = float(np.std(tr[TGT].values - m.predict(tr[feats])))
    return M.Predictive(mean=yhat, std=np.full(len(te), resid), kind=M.KIND_RESIDUAL)


def catboost_all(tr, te):
    from catboost import CatBoostRegressor
    feats = CAT + CONT
    m = CatBoostRegressor(iterations=300, random_seed=42, verbose=0)
    # Pass DataFrames so CatBoost keeps int categorical vs float continuous dtypes.
    m.fit(tr[feats], tr[TGT].values, cat_features=list(range(len(CAT))))
    yhat = m.predict(te[feats])
    resid = float(np.std(tr[TGT].values - m.predict(tr[feats])))
    return M.Predictive(mean=yhat, std=np.full(len(te), resid), kind=M.KIND_RESIDUAL)


def hybrid(tr, va, te):
    m = SMM(CAT, TGT, mode="nig", cross_fit=True, kappa0=1.0, epochs=300, seed=42).fit(tr, va)
    resid_tr = tr[TGT].values - m.predict(tr)
    rm = lgb.LGBMRegressor(n_estimators=300, num_leaves=31, random_state=42,
                           verbose=-1).fit(tr[CONT], resid_tr)
    mean = m.predict(te) + rm.predict(te[CONT])
    _, smm_std = m.predict_with_uncertainty(te)
    resid_std = float(np.std(resid_tr - rm.predict(tr[CONT])))
    std = np.sqrt(np.asarray(smm_std) ** 2 + resid_std ** 2)
    return M.Predictive(mean=mean, std=std, kind="hybrid")


def main():
    tr, va, te = load()
    y = te[TGT].values
    rows = []

    def add(label, pred):
        rows.append(dict(setting=label, **M.score(pred, y)))
        print(f"  {label:22s} RMSE={rows[-1]['RMSE']:.4f} NLL={rows[-1]['NLL']:.4f} "
              f"CRPS={rows[-1]['CRPS']:.4f} Cov95={rows[-1]['Cov95']:.3f}", flush=True)

    print("=== diamonds_mixed continuous-feature ablation ===", flush=True)
    add("SMM cat-only", smm_pred(CAT, tr, va, te)[0])
    for B in (4, 8, 16):
        trb, vab, teb, feats = bin_continuous(tr, va, te, B)
        add(f"SMM binned(B={B})", smm_pred(feats, trb, vab, teb)[0])
    add("LightGBM cat-only", lgbm_pred(tr, te, CAT))
    add("LightGBM all-feat", lgbm_pred(tr, te, CAT + CONT))
    add("CatBoost all-feat", catboost_all(tr, te))
    add("Hybrid SMM+residual", hybrid(tr, va, te))

    for r in rows:
        r["dataset"] = "diamonds_mixed"
    Man.append_table(rows, "continuous", keys=["dataset", "setting"])
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "continuous_ablation.csv", index=False)
    print(f"\nwrote {len(rows)} continuous-ablation rows")


if __name__ == "__main__":
    main()
