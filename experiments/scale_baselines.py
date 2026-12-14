"""Tuned gradient-boosting baselines for the large-data runs (experiments/hsmm_large.py).

The grids, the selection criterion (validation CRPS) and the predictive distributions
are those of experiments/tuned_baselines.py: LightGBM and CatBoost with a Gaussian of
the training residual standard deviation, NGBoost with its Normal output, and
split-conformal intervals around the selected CatBoost. tuned_baselines one-hot encodes
the features, which is impractical with thousands of levels (Black Friday), so here
LightGBM and CatBoost use their native categorical handling and NGBoost the integer
codes of the categories. Import this module only in a process that imports LightGBM
before torch (experiments.ompfix).

Usage: python -I experiments/scale_baselines.py <dataset> <path to OpenML parquet>
       [--threads T] [--skip-ngboost]          (one split, seed 42)
"""
import sys
import json
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401,E402  (LightGBM before torch)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from experiments import metrics as M  # noqa: E402
from experiments import baselines as B  # noqa: E402
from experiments.tuned_baselines import GRIDS, _configs  # noqa: E402


def run_baselines(tr, va, te, cats, bins, threads=4, ngboost=True, log=print):
    """{method: metric dict} for the tuned comparators on one split (target column "y")."""
    y_tr, y_va, y = (d["y"].to_numpy(float) for d in (tr, va, te))
    results = {}

    def report(label, pred, params, t0):
        res = M.score(pred, y, bins=bins)
        res.update(params=str(params), fit_seconds=time.perf_counter() - t0)
        results[label] = res
        log(f"{label}: RMSE {res['RMSE']:.4f}  CRPS {res['CRPS']:.4f}  LS {res['LS']:.4f}  "
            f"Cov95 {res['Cov95']:.3f}  ({params}; {res['fit_seconds']:.0f}s)")

    def select(configs, fit, x_tr, x_va):
        best = (np.inf, None, None)
        for p in configs:
            m = fit(p)
            sd = float(np.std(y_tr - m.predict(x_tr)))
            v = M.crps_gaussian(y_va, m.predict(x_va), np.full(len(y_va), sd))
            if v < best[0]:
                best = (v, p, m)
        return best

    # LightGBM, native categoricals
    import lightgbm as lgb
    levels = {c: sorted(set(tr[c]) | set(va[c]) | set(te[c])) for c in cats}
    dtypes = {c: pd.CategoricalDtype(levels[c]) for c in cats}
    xl = [d[cats].astype(dtypes) for d in (tr, va, te)]
    t0 = time.perf_counter()
    _, p, m = select(_configs(GRIDS["LightGBM"]),
                     lambda p: lgb.LGBMRegressor(random_state=42, verbose=-1, n_jobs=threads,
                                                 **p).fit(xl[0], y_tr), xl[0], xl[1])
    sd = float(np.std(y_tr - m.predict(xl[0])))
    report("LightGBM", M.Predictive(mean=m.predict(xl[2]), std=np.full(len(te), sd),
                                    kind=M.KIND_RESIDUAL), p, t0)

    # CatBoost, native categoricals
    from catboost import CatBoostRegressor
    xc = [d[cats].values for d in (tr, va, te)]
    t0 = time.perf_counter()
    _, p, m = select(_configs(GRIDS["CatBoost"]),
                     lambda p: CatBoostRegressor(random_seed=42, verbose=0, thread_count=threads,
                                                 **p).fit(xc[0], y_tr,
                                                          cat_features=list(range(len(cats)))),
                     xc[0], xc[1])
    sd = float(np.std(y_tr - m.predict(xc[0])))
    report("CatBoost", M.Predictive(mean=m.predict(xc[2]), std=np.full(len(te), sd),
                                    kind=M.KIND_RESIDUAL), p, t0)
    yhat, lo, hi = B._split_conformal(m.predict(xc[1]), y_va, m.predict(xc[2]))
    report("Conformal CatBoost", M.Predictive(mean=yhat, lo=lo, hi=hi, kind=M.KIND_CONFORMAL),
           p, t0)

    if not ngboost:
        return results
    # NGBoost on integer category codes
    from ngboost import NGBRegressor
    from ngboost.distns import Normal
    from sklearn.tree import DecisionTreeRegressor
    xn = [np.column_stack([d[c].map({v: i for i, v in enumerate(levels[c])}).to_numpy()
                           for c in cats]).astype(float) for d in (tr, va, te)]
    t0 = time.perf_counter()
    best = (np.inf, None, None)
    for p in _configs(GRIDS["NGBoost"]):
        m = NGBRegressor(Dist=Normal, Base=DecisionTreeRegressor(criterion="friedman_mse",
                                                                 max_depth=p["max_depth"]),
                         n_estimators=p["n_estimators"], learning_rate=p["learning_rate"],
                         verbose=False, random_state=42).fit(xn[0], y_tr)
        d = m.pred_dist(xn[1])
        v = M.crps_gaussian(y_va, np.asarray(d.loc), np.asarray(d.scale))
        if v < best[0]:
            best = (v, p, m)
    d = best[2].pred_dist(xn[2])
    report("NGBoost", M.Predictive(mean=np.asarray(d.loc), std=np.asarray(d.scale),
                                   kind=M.KIND_DISTRIBUTIONAL), best[1], t0)
    return results


def main():
    from experiments import datasets as D
    from experiments.hsmm_large import load, recorded
    name, path = sys.argv[1], sys.argv[2]
    threads = int(sys.argv[sys.argv.index("--threads") + 1]) if "--threads" in sys.argv else 4
    full, cats = load(name, path)
    tr, va, te = D.resplit(full, cats, "y", 42)
    res = run_baselines(tr, va, te, cats, recorded(name, te["y"].to_numpy(float)), threads,
                        ngboost="--skip-ngboost" not in sys.argv,
                        log=lambda s: print(s, flush=True))
    out = ROOT / "results" / "tables" / "hsmm_scale"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{name}_baselines.json", "w") as fh:
        json.dump(res, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
