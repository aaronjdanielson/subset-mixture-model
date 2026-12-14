"""
Centralized dataset configs, loaders, and default SMM hyperparameters.

Single source of truth for which columns are categorical, what the target is,
and how splits are produced — so every experiment script and the manifest agree.
"""

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

DATASETS = {
    "nba": {
        "cat_cols": ["home_team", "visitor_team", "arena_name",
                     "start_hour", "day_of_week", "month"],
        "target": "attendance",
        "val_file": "val.csv",
        "fixed_split": True,           # temporal split; do not re-split across seeds
    },
    "bike_sharing": {
        "cat_cols": ["season", "holiday", "weekday", "weathersit", "workingday"],
        "target": "log_cnt", "val_file": "val.csv", "fixed_split": False,
    },
    "student_performance": {
        "cat_cols": ["school", "sex", "address", "Mjob", "Fjob"],
        "target": "G3", "val_file": "val.csv", "fixed_split": False,
    },
    "ames_housing": {
        "cat_cols": ["Neighborhood", "BldgType", "HouseStyle",
                     "Foundation", "GarageType"],
        "target": "log_price", "val_file": "val.csv", "fixed_split": False,
    },
    "diamonds": {
        "cat_cols": ["cut", "color", "clarity"],
        "target": "log_price", "val_file": "val.csv", "fixed_split": False,
    },
    "forest_fires": {
        "cat_cols": ["month", "day", "X", "Y"],
        "target": "log_area", "val_file": "val.csv", "fixed_split": False,
    },
}

# Default SMM (0.2) hyperparameters for paper runs (cross-fit + NIG by default).
SMM_DEFAULTS = dict(kappa0=1.0, a0=2.0, alpha0=0.1, lam=0.0,
                    cross_fit=True, K=5, epochs=400, lr=0.05, patience=40)


def _encode(train, val, test, cat_cols):
    """Integer-encode categoricals using training categories (shared across splits)."""
    for col in cat_cols:
        if not pd.api.types.is_numeric_dtype(train[col]):
            cats = pd.CategoricalDtype(
                categories=train[col].astype("category").cat.categories)
            train[col] = train[col].astype(cats).cat.codes.astype(int)
            val[col] = val[col].astype(cats).cat.codes.astype(int)
            test[col] = test[col].astype(cats).cat.codes.astype(int)
    return train, val, test


def available(name):
    return (DATA_DIR / name / "train.csv").exists()


def load_splits(name):
    """Load the canonical train/val/test split for `name` (integer-encoded)."""
    cfg = DATASETS[name]
    d = DATA_DIR / name
    keep = cfg["cat_cols"] + [cfg["target"]]
    tr = pd.read_csv(d / "train.csv")[keep].dropna().reset_index(drop=True)
    va = pd.read_csv(d / cfg.get("val_file", "val.csv"))[keep].dropna().reset_index(drop=True)
    te = pd.read_csv(d / "test.csv")[keep].dropna().reset_index(drop=True)
    return _encode(tr, va, te, cfg["cat_cols"])


def load_full(name):
    """Concatenate all splits (for seed re-splitting on non-fixed datasets)."""
    cfg = DATASETS[name]
    d = DATA_DIR / name
    keep = cfg["cat_cols"] + [cfg["target"]]
    parts = [pd.read_csv(d / f)[keep] for f in
             ("train.csv", cfg.get("val_file", "val.csv"), "test.csv")]
    return pd.concat(parts, ignore_index=True).dropna().reset_index(drop=True)


def resplit(full_df, cat_cols, target, seed, val_frac=0.15, test_frac=0.15):
    """Random seed-dependent split (used by multi-seed on non-fixed datasets)."""
    from sklearn.model_selection import train_test_split
    tv, te = train_test_split(full_df, test_size=test_frac, random_state=seed)
    tr, va = train_test_split(tv, test_size=val_frac / (1 - test_frac), random_state=seed)
    tr, va, te = (x.reset_index(drop=True) for x in (tr, va, te))
    return _encode(tr, va, te, cat_cols)


def splits_for_seed(name, seed):
    """train/val/test for a given seed: fixed split for NBA, else re-split."""
    cfg = DATASETS[name]
    if cfg.get("fixed_split"):
        return load_splits(name)
    return resplit(load_full(name), cfg["cat_cols"], cfg["target"], seed)


# ---------------------------------------------------------------------------
# Observation rules: the interval of target values that the recording process maps
# to each recorded value. Used for the log score of the recorded outcome,
# -log P(lo < Y <= hi | x), which is comparable across continuous, discrete and
# point-mass predictive distributions (no + log(width) adjustment).
#   nba        attendance, integer                  [a - 1/2, a + 1/2]   (a = 0: (-inf, 1/2])
#   student    G3 grade, integer 0..20              [g - 1/2, g + 1/2], end bins open
#   bike       log1p(count), integer count          log1p([c - 1/2, c + 1/2])
#   ames, diamonds  log(price), whole dollars       log([p - 1/2, p + 1/2])
#   forest     log1p(area), area to 0.01 ha; a recorded 0 means area < 0.01 ha
#              (Cortez & Morais 2007): zero -> (-inf, log1p(0.01)], else log1p([a -/+ 0.005])
def recorded_interval(name, y):
    y = np.asarray(y, float)
    inf = np.inf
    if name == "nba":
        a = np.round(y); lo, hi = a - 0.5, a + 0.5
        lo = np.where(a <= 0, -inf, lo)
    elif name == "student_performance":
        g = np.round(y); lo, hi = g - 0.5, g + 0.5
        lo = np.where(g <= 0, -inf, lo); hi = np.where(g >= 20, inf, hi)
    elif name == "bike_sharing":
        c = np.round(np.expm1(y))
        lo = np.where(c >= 1, np.log1p(np.maximum(c - 0.5, 0.0)), -inf); hi = np.log1p(c + 0.5)
    elif name in ("ames_housing", "diamonds"):
        p = np.round(np.exp(y)); lo, hi = np.log(p - 0.5), np.log(p + 0.5)
    elif name == "forest_fires":
        a = np.round(np.expm1(y), 2); zero = a < 0.005
        lo = np.where(zero, -inf, np.log1p(np.maximum(a - 0.005, 0.0)))
        hi = np.where(zero, np.log1p(0.01), np.log1p(a + 0.005))
    else:
        raise KeyError(name)
    assert np.all((lo < y + 1e-9) & (y <= hi + 1e-9)), name
    return lo, hi


def recorded_zero(name, y):
    """Rows recorded as a point-mass value (Forest Fires: burned area recorded as 0)."""
    if name == "forest_fires":
        return np.round(np.expm1(np.asarray(y, float)), 2) < 0.005
    return None
