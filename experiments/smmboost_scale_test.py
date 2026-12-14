"""Scale test for experiments/scalable_smmboost.py on two large all-categorical datasets
(one random 70/15/15 split each). A timing and sanity check, NOT the evaluation
protocol: the gradient-boosting comparators use default hyperparameters.

  sgemm         SGEMM GPU kernel performance (OpenML 44961): 14 tuning parameters,
                241,600 configurations; response log(Run1) (run time, ms).
  black_friday  Black Friday (OpenML 41540): 9 categorical customer/product fields,
                166,821 purchases; response Purchase.

Usage: python -I experiments/smmboost_scale_test.py <dataset> <path to OpenML parquet>
       [--subsets M] [--rows R] [--seed S]
"""
import sys
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401,E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from experiments import datasets as D, metrics as M  # noqa: E402
from experiments import scalable_smmboost as SB  # noqa: E402


def load(name, path):
    df = pd.read_parquet(path)
    if name == "sgemm":
        cats = [c for c in df.columns if c not in ("Run1", "Run2", "Run3", "Run4")]
        df = df[cats].assign(y=np.log(df["Run1"].astype(float)))
    elif name == "black_friday":
        cats = [c for c in df.columns if c != "Purchase"]
        df = df[cats].assign(y=df["Purchase"].astype(float))
    else:
        raise KeyError(name)
    for c in cats:
        df[c] = df[c].astype(str)
    return df.dropna().reset_index(drop=True), cats


def arg(flag, default, cast=int):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main():
    name, path = sys.argv[1], sys.argv[2]
    m, rows, seed = arg("--subsets", None), arg("--rows", 20000), arg("--seed", 42)
    full, cats = load(name, path)
    tr, va, te = D.resplit(full, cats, "y", seed)
    y_va, y = va["y"].to_numpy(float), te["y"].to_numpy(float)
    print(f"{name}: train/val/test {len(tr)}/{len(va)}/{len(te)}, D={len(cats)}, "
          f"|S_2|={len(SB.dictionary(len(cats), 2))}, subsets/stage={m}, weight rows={rows}", flush=True)

    r = SB.boost_mean(tr, va, te, cats, "y", base_k=2, seed=seed, subsets_per_stage=m,
                      weight_rows=rows)
    per = r["seconds"] / r["stages_run"]
    print(f"SMMBoost mean: best stage {r['best_stage']}/{r['stages_run']}, {r['seconds']:.0f}s "
          f"({per:.2f}s/stage; " + ", ".join(f"{k} {v:.0f}s" for k, v in r["timing"].items())
          + f"), cache {r['cache_mb']:.0f} MB", flush=True)
    t0 = time.perf_counter()
    e_va, e_te = y_va - r["f_va"], y - r["f_te"]
    head = SB.ResidualHead(va, te, cats, e_va, k=2, seed=seed)
    t_head = time.perf_counter() - t0
    te_r = te.copy(); te_r["y"] = e_te
    t0 = time.perf_counter()
    res = M.score(M.Predictive(mean=head.predict(te_r), kind=M.KIND_MIXTURE, smm=head, df=te_r), e_te)
    print(f"SMMBoost: RMSE {res['RMSE']:.4f}  CRPS {res['CRPS']:.4f}  Cov95 {res['Cov95']:.3f}  "
          f"(head fit {t_head:.0f}s, scoring {time.perf_counter() - t0:.0f}s)", flush=True)

    # untuned comparators with a training-residual Gaussian head (sanity only)
    import lightgbm as lgb
    from catboost import CatBoostRegressor
    Xtr, Xte = tr[cats].astype("category"), te[cats].astype("category")
    for label, mk in (("LightGBM (default)", lambda: lgb.LGBMRegressor(verbose=-1, random_state=seed)),
                      ("CatBoost (default)", lambda: CatBoostRegressor(verbose=0, random_seed=seed))):
        t0 = time.perf_counter()
        mdl = mk()
        if label.startswith("CatBoost"):
            mdl.fit(tr[cats], tr["y"], cat_features=list(range(len(cats))))
            p_tr, p_te = mdl.predict(tr[cats]), mdl.predict(te[cats])
        else:
            mdl.fit(Xtr, tr["y"])
            p_tr, p_te = mdl.predict(Xtr), mdl.predict(Xte)
        sd = float(np.std(tr["y"].to_numpy() - p_tr))
        s = M.score(M.Predictive(mean=p_te, std=np.full(len(te), sd), kind=M.KIND_RESIDUAL), y)
        print(f"{label}: RMSE {s['RMSE']:.4f}  CRPS {s['CRPS']:.4f}  Cov95 {s['Cov95']:.3f}  "
              f"({time.perf_counter() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
