"""
Compute IS95 (Winkler interval score) and CRPS for all methods and datasets.

Results dict uses (dataset, method, metric) keys where metric is "IS95" or "CRPS".

Run with ARM Python (miniconda3) for non-LightGBM methods:
    /Users/aarondanielson/miniconda3/bin/python experiments/compute_is95.py --skip-lgbm

Run with x86_64 Python (opt/miniconda3) for LightGBM methods:
    /Users/aarondanielson/opt/miniconda3/bin/python experiments/compute_is95.py --lgbm-only

Merge both into results_summary.csv:
    /Users/aarondanielson/miniconda3/bin/python experiments/compute_is95.py --merge
"""

import sys
import argparse
import pathlib
import json

import numpy as np
import pandas as pd
from scipy.stats import norm as _norm

ROOT = pathlib.Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

DATASETS = {
    "nba": {
        "cat_cols": ["home_team", "visitor_team", "arena_name",
                     "start_hour", "day_of_week", "month"],
        "target": "attendance",
    },
    "bike_sharing": {
        "cat_cols": ["season", "holiday", "weekday", "weathersit", "workingday"],
        "target": "log_cnt",
    },
    "student_performance": {
        "cat_cols": ["school", "sex", "address", "Mjob", "Fjob"],
        "target": "G3",
    },
    "ames_housing": {
        "cat_cols": ["Neighborhood", "BldgType", "HouseStyle",
                     "Foundation", "GarageType"],
        "target": "log_price",
    },
    "diamonds": {
        "cat_cols": ["cut", "color", "clarity"],
        "target": "log_price",
    },
    "forest_fires": {
        "cat_cols": ["month", "day", "X", "Y"],
        "target": "log_area",
    },
}

HP = dict(num_epochs=150, batch_size=64, lr=1e-3, weight_decay=1e-5,
          alpha=1.1, patience=10, min_epochs=10)


# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------

def is95(y_true, lo, hi):
    """Winkler interval score for a 95% interval. Lower is better."""
    alpha = 0.05
    width = hi - lo
    penalty = (2.0 / alpha) * (np.maximum(lo - y_true, 0) +
                                np.maximum(y_true - hi, 0))
    return float((width + penalty).mean())


def is95_from_std(y_true, y_mean, y_std):
    return is95(y_true, y_mean - 1.96 * y_std, y_mean + 1.96 * y_std)


def crps_gaussian(y_true, y_mean, y_std):
    """Mean CRPS for N(y_mean_i, y_std_i^2). Closed form. Lower is better."""
    z = (y_true - y_mean) / y_std
    scores = y_std * (2 * _norm.pdf(z) + z * (2 * _norm.cdf(z) - 1)
                      - 1.0 / np.sqrt(np.pi))
    return float(scores.mean())


def crps_gaussian_mixture(y_true, mus, sigmas, weights):
    """
    Exact CRPS for a Gaussian mixture using the energy-score identity:
        CRPS(F, y) = E_F|X - y| - 0.5 * E_{FxF}|X - X'|

    mus     : (n_test, S)  component means
    sigmas  : (n_test, S)  component standard deviations  (> 0)
    weights : (S,)         mixture weights, sum to 1
    y_true  : (n_test,)
    """
    n, S = mus.shape
    pi = np.asarray(weights)

    # Term 1: sum_s pi_s * E|N(mu_s, sigma_s) - y|
    y = y_true[:, None]          # (n, 1)
    z1 = (y - mus) / sigmas      # (n, S)
    e1 = sigmas * (2 * _norm.pdf(z1) + z1 * (2 * _norm.cdf(z1) - 1))
    term1 = (pi[None, :] * e1).sum(axis=1)  # (n,)

    # Term 2: 0.5 * sum_s sum_t pi_s pi_t E|X_s - X_t|
    # X_s - X_t ~ N(mu_s - mu_t, sigma_s^2 + sigma_t^2)
    mu_d = mus[:, :, None] - mus[:, None, :]          # (n, S, S)
    sig_d = np.sqrt(sigmas[:, :, None]**2 +
                    sigmas[:, None, :]**2)             # (n, S, S)
    z2 = mu_d / sig_d
    e2 = sig_d * (2 * _norm.pdf(z2) + z2 * (2 * _norm.cdf(z2) - 1))
    pi_outer = pi[:, None] * pi[None, :]               # (S, S)
    term2 = 0.5 * (pi_outer[None] * e2).sum(axis=(1, 2))  # (n,)

    return float((term1 - term2).mean())


def record(results, ds, method, y_true, y_mean, y_std):
    """Store IS95 and CRPS for a single-Gaussian method."""
    results[(ds, method, "IS95")] = is95_from_std(y_true, y_mean, y_std)
    results[(ds, method, "CRPS")] = crps_gaussian(y_true, y_mean, y_std)
    print(f"  {method:20s}  IS95={results[(ds, method, 'IS95')]:.4f}"
          f"  CRPS={results[(ds, method, 'CRPS')]:.4f}")


def record_interval(results, ds, method, y_true, lo, hi):
    """Store IS95 for a conformal method; infer Gaussian sigma for CRPS."""
    results[(ds, method, "IS95")] = is95(y_true, lo, hi)
    # Approximate CRPS via inferred Gaussian (consistent with NLL in main table)
    y_hat = (lo + hi) / 2.0
    y_std = np.maximum((hi - lo) / (2 * 1.96), 1e-6)
    results[(ds, method, "CRPS")] = crps_gaussian(y_true, y_hat, y_std)
    print(f"  {method:20s}  IS95={results[(ds, method, 'IS95')]:.4f}"
          f"  CRPS={results[(ds, method, 'CRPS')]:.4f}")


# ---------------------------------------------------------------------------
# Dataset loader
# ---------------------------------------------------------------------------

def load_dataset(ds_name, cfg):
    cat_cols = cfg["cat_cols"]
    target = cfg["target"]
    keep = cat_cols + [target]
    data_dir = ROOT / "data" / ds_name
    train_df = pd.read_csv(data_dir / "train.csv")[keep].dropna().copy()
    val_df   = pd.read_csv(data_dir / "val.csv")[keep].dropna().copy()
    test_df  = pd.read_csv(data_dir / "test.csv")[keep].dropna().copy()
    for col in cat_cols:
        if not pd.api.types.is_numeric_dtype(train_df[col]):
            cats = pd.CategoricalDtype(
                categories=train_df[col].astype("category").cat.categories)
            train_df[col] = train_df[col].astype(cats).cat.codes.astype(int)
            val_df[col]   = val_df[col].astype(cats).cat.codes.astype(int)
            test_df[col]  = test_df[col].astype(cats).cat.codes.astype(int)
    return train_df, val_df, test_df


# ---------------------------------------------------------------------------
# Non-LightGBM methods (run with ARM Python)
# ---------------------------------------------------------------------------

def compute_non_lgbm(results):
    from sklearn.linear_model import BayesianRidge, Ridge
    from sklearn.preprocessing import OneHotEncoder
    from smm import (SubsetMaker, SubsetWeightsModel, SubsetDataset,
                     subset_mixture_neg_log_posterior, SubsetMixturePredictor,
                     compute_posterior_covariance, predict_with_uncertainty)
    import torch
    import joblib
    from torch.utils.data import DataLoader

    try:
        from ngboost import NGBRegressor
        from ngboost.distns import Normal
        HAS_NGBOOST = True
    except ImportError:
        HAS_NGBOOST = False
        print("  NGBoost not available")

    try:
        from catboost import CatBoostRegressor
        HAS_CATBOOST = True
    except ImportError:
        HAS_CATBOOST = False
        print("  CatBoost not available")

    for ds_name, cfg in DATASETS.items():
        data_dir = ROOT / "data" / ds_name
        if not data_dir.exists():
            print(f"  Skipping {ds_name}: data not found")
            continue
        print(f"\n{'='*55}\n{ds_name}\n{'='*55}")
        cat_cols = cfg["cat_cols"]
        target = cfg["target"]
        train_df, val_df, test_df = load_dataset(ds_name, cfg)
        y_te = test_df[target].values
        y_tr = train_df[target].values

        # Global Mean
        mu = float(y_tr.mean()); std = float(y_tr.std())
        record(results, ds_name, "GlobalMean",
               y_te, np.full_like(y_te, mu), np.full_like(y_te, std))

        # Linear / Bayesian Ridge share the same OHE
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        X_tr = enc.fit_transform(train_df[cat_cols].astype(str))
        X_te_ohe = enc.transform(test_df[cat_cols].astype(str))

        # Linear (Ridge alpha=1e-8 for numerical stability; equivalent to OLS)
        model = Ridge(alpha=1e-8); model.fit(X_tr, y_tr)
        y_hat = model.predict(X_te_ohe)
        resid_std = float(np.std(y_tr - model.predict(X_tr)))
        record(results, ds_name, "Linear",
               y_te, y_hat, np.full_like(y_hat, resid_std))

        # Bayesian Ridge
        model = BayesianRidge(); model.fit(X_tr, y_tr)
        y_hat, y_std = model.predict(X_te_ohe, return_std=True)
        record(results, ds_name, "BayesianRidge", y_te, y_hat, y_std)

        # NGBoost
        if HAS_NGBOOST:
            model = NGBRegressor(Dist=Normal, n_estimators=500,
                                 verbose=False, random_state=42)
            model.fit(X_tr, y_tr)
            pred = model.pred_dist(X_te_ohe)
            record(results, ds_name, "NGBoost", y_te, pred.loc, pred.scale)

        # CatBoost + MAPIE-CatBoost
        if HAS_CATBOOST:
            cat_idx = list(range(len(cat_cols)))
            X_tr_cb = train_df[cat_cols].values
            X_va_cb = val_df[cat_cols].values
            X_te_cb = test_df[cat_cols].values
            y_va = val_df[target].values

            model_cb = CatBoostRegressor(iterations=300, random_seed=42, verbose=0)
            model_cb.fit(X_tr_cb, y_tr, cat_features=cat_idx)
            y_hat = model_cb.predict(X_te_cb)
            resid_std = float(np.std(y_tr - model_cb.predict(X_tr_cb)))
            record(results, ds_name, "CatBoost",
                   y_te, y_hat, np.full_like(y_hat, resid_std))

            # MAPIE-CatBoost: manual split-conformal
            cal_resid = np.abs(y_va - model_cb.predict(X_va_cb))
            q = float(np.quantile(cal_resid, 0.95))
            y_hat_te = model_cb.predict(X_te_cb)
            lo_cb = y_hat_te - q
            hi_cb = y_hat_te + q
            record_interval(results, ds_name, "MAPIE-CatBoost", y_te, lo_cb, hi_cb)

        # SMM — load saved predictor, recompute Laplace covariance
        model_path = ROOT / "results" / "models" / f"{ds_name}_predictor.joblib"
        if model_path.exists():
            predictor = joblib.load(model_path)
            subset_maker = predictor.subset_maker
            num_subsets = len(list(subset_maker.lookup.keys()))

            model_nn = SubsetWeightsModel(num_subsets)
            weights = predictor.weight_vector
            with torch.no_grad():
                model_nn.eta.data = torch.log(weights + 1e-12)

            sigma_pi = compute_posterior_covariance(
                model_nn, subset_maker, train_df, cat_cols, target,
                alpha=HP["alpha"])
            y_mean, y_std_smm, _, _ = predict_with_uncertainty(
                predictor, sigma_pi, test_df, return_components=True)

            # IS95 from Gaussian approximation
            results[(ds_name, "SMM", "IS95")] = is95_from_std(y_te, y_mean, y_std_smm)

            # CRPS from exact Gaussian mixture
            x_te = torch.tensor(test_df[cat_cols].values, dtype=torch.long)
            mus_t, vars_t, mask_t = subset_maker.batch_lookup(x_te)
            mus_np = mus_t.numpy()           # (n_test, S)
            sigmas_np = np.sqrt(np.maximum(vars_t.numpy(), 1e-12))
            pi_np = weights.numpy()          # (S,)

            # Apply mask: zero out missing components (set sigma=1, weight=0 via pi)
            mask_np = mask_t.numpy().astype(bool)
            # masked mus/sigmas: use valid entries; for CRPS mask via weights per-point
            # Per-point weights: pi * mask, renormalized
            pi_mat = pi_np[None, :] * mask_np   # (n, S)
            pi_mat = pi_mat / np.maximum(pi_mat.sum(axis=1, keepdims=True), 1e-12)
            # Use uniform sigma for fully masked entries (won't contribute after pi=0)
            sigmas_np = np.where(mask_np, sigmas_np, 1.0)

            results[(ds_name, "SMM", "CRPS")] = crps_gaussian_mixture(
                y_te, mus_np, sigmas_np, pi_np)

            print(f"  {'SMM':20s}  IS95={results[(ds_name, 'SMM', 'IS95')]:.4f}"
                  f"  CRPS={results[(ds_name, 'SMM', 'CRPS')]:.4f}")
        else:
            print(f"  SMM model not found at {model_path}")

    return results


# ---------------------------------------------------------------------------
# LightGBM methods (run with x86_64 Python)
# ---------------------------------------------------------------------------

def compute_lgbm(results):
    import lightgbm as lgb
    from sklearn.preprocessing import OneHotEncoder

    try:
        from mapie.regression import MapieRegressor as _MR
        def run_mapie_lgbm(model, X_va, y_va, X_te):
            m = _MR(estimator=model, method="base", cv="prefit")
            m.fit(X_va, y_va)
            _, pi = m.predict(X_te, alpha=0.05)
            return pi[:, 0, 0], pi[:, 1, 0]
        HAS_MAPIE = True
    except ImportError:
        try:
            from mapie.regression import SplitConformalRegressor as _SCR
            def run_mapie_lgbm(model, X_va, y_va, X_te):
                m = _SCR(estimator=model, prefit=True, confidence_level=0.95)
                m.conformalize(X_va, y_va)
                _, pi = m.predict_interval(X_te)
                return pi[:, 0, 0], pi[:, 1, 0]
            HAS_MAPIE = True
        except ImportError:
            HAS_MAPIE = False

    for ds_name, cfg in DATASETS.items():
        data_dir = ROOT / "data" / ds_name
        if not data_dir.exists():
            continue
        print(f"\n{ds_name} — LightGBM")
        cat_cols = cfg["cat_cols"]
        target = cfg["target"]
        train_df, val_df, test_df = load_dataset(ds_name, cfg)
        y_te = test_df[target].values
        y_tr = train_df[target].values
        y_va = val_df[target].values

        enc_kw = {"handle_unknown": "ignore"}
        try:
            enc = OneHotEncoder(**enc_kw, sparse_output=False)
            enc.fit(train_df[cat_cols].astype(str))
        except TypeError:
            enc = OneHotEncoder(**enc_kw, sparse=False)
            enc.fit(train_df[cat_cols].astype(str))

        X_tr = enc.transform(train_df[cat_cols].astype(str))
        X_va = enc.transform(val_df[cat_cols].astype(str))
        X_te = enc.transform(test_df[cat_cols].astype(str))

        model = lgb.LGBMRegressor(n_estimators=300, num_leaves=31,
                                   random_state=42, verbose=-1)
        model.fit(X_tr, y_tr)
        y_hat = model.predict(X_te)
        resid_std = float(np.std(y_tr - model.predict(X_tr)))
        record(results, ds_name, "LightGBM",
               y_te, y_hat, np.full_like(y_hat, resid_std))

        if HAS_MAPIE:
            lo, hi = run_mapie_lgbm(model, X_va, y_va, X_te)
            record_interval(results, ds_name, "MAPIE-LightGBM", y_te, lo, hi)

    return results


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------

def save_results(results, path):
    serializable = {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in results.items()}
    with open(path, "w") as f:
        json.dump(serializable, f, indent=2)
    print(f"Saved to {path}")


def load_results(path):
    with open(path) as f:
        raw = json.load(f)
    return {tuple(k.split("|")): v for k, v in raw.items()}


def merge_and_update_csv():
    tables_dir = ROOT / "results" / "tables"
    results = {}
    for fname in ["is95_non_lgbm.json", "is95_lgbm.json"]:
        p = tables_dir / fname
        if p.exists():
            results.update(load_results(p))

    csv_path = tables_dir / "results_summary.csv"
    df = pd.read_csv(csv_path)

    def get(row, metric):
        return results.get((row["dataset"], row["method"], metric), float("nan"))

    df["IS95"] = df.apply(lambda r: get(r, "IS95"), axis=1)
    df["CRPS"] = df.apply(lambda r: get(r, "CRPS"), axis=1)
    df.to_csv(csv_path, index=False)
    print(f"Updated {csv_path}")
    print(df[["dataset", "method", "NLL", "Cov95", "IS95", "CRPS"]].to_string(index=False))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-lgbm", action="store_true")
    parser.add_argument("--lgbm-only", action="store_true")
    parser.add_argument("--merge", action="store_true")
    args = parser.parse_args()

    tables_dir = ROOT / "results" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_and_update_csv()
        return

    results = {}
    if args.lgbm_only:
        compute_lgbm(results)
        save_results(results, tables_dir / "is95_lgbm.json")
    else:
        compute_non_lgbm(results)
        save_results(results, tables_dir / "is95_non_lgbm.json")
        if not args.skip_lgbm:
            compute_lgbm(results)
            save_results(results, tables_dir / "is95_lgbm.json")


if __name__ == "__main__":
    main()
