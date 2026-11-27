"""
Sparse observed subset-cell lattice: reusable machinery for examining the sparse
observation structure of subsets of categorical variables.

Extracted from the (experimental) Universe-Discovery layer so it can back future
features -- notably hierarchical shrinkage of cell means toward supported
lower-order parents. Nothing here fits a predictor; it only summarizes which
subset cells are observed, their Gaussian sufficient statistics, the support
frontier of maximal supported projections, subset parent/projection relations,
and out-of-fold log-scores.

    n    = cell size,
    mean = cell sample mean,
    S    = sum of squared deviations = sum_i (y_i - mean)^2.

Cells map to Student-t predictive parameters via the conjugate NIG model in
``smm.cells``.
"""

import itertools
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .. import cells as _cells

Subset = Tuple[str, ...]
Cell = Tuple[int, ...]


# --------------------------------------------------------------------------- #
# Subset enumeration and parent/projection relations
# --------------------------------------------------------------------------- #
def powerset(features: Sequence[str], min_order: int, max_order: int) -> List[Subset]:
    """All feature subsets with ``min_order <= |s| <= max_order``."""
    out: List[Subset] = []
    for r in range(max(1, min_order), min(max_order, len(features)) + 1):
        out.extend(tuple(s) for s in itertools.combinations(features, r))
    return out


def subset_parent_subsets(subset: Subset, max_parent_order: int) -> List[Subset]:
    """Proper lower-order sub-subsets of ``subset`` (candidate backoff parents),
    most specific first."""
    parents: List[Subset] = []
    for r in range(1, min(max_parent_order, len(subset) - 1) + 1):
        parents.extend(tuple(s) for s in itertools.combinations(subset, r))
    parents.sort(key=lambda x: (-len(x), x))
    return parents


def project_cell(subset: Subset, cell: Cell, parent: Subset) -> Cell:
    """Project a ``subset`` cell onto one of its parent subsets."""
    pos = {f: i for i, f in enumerate(subset)}
    return tuple(int(cell[pos[f]]) for f in parent)


# --------------------------------------------------------------------------- #
# Observed-cell sufficient statistics
# --------------------------------------------------------------------------- #
def cell_stats_for_subset(df: pd.DataFrame, subset: Subset, target_col: str) -> pd.DataFrame:
    """Observed-cell Gaussian sufficient statistics (n, mean, S) for one subset."""
    if not subset:
        raise ValueError("subset must be non-empty")
    g = (
        df[list(subset) + [target_col]]
        .groupby(list(subset), dropna=False)
        .agg(n=(target_col, "count"), mean=(target_col, "mean"), var=(target_col, "var"))
        .reset_index()
    )
    n = g["n"].to_numpy(float)
    var = g["var"].to_numpy(float)
    g["S"] = np.where(n > 1, np.nan_to_num(var) * (n - 1.0), 0.0)
    return g.drop(columns=["var"])


def row_keys(df: pd.DataFrame, subset: Subset) -> List[Cell]:
    """Per-row cell key tuples for ``subset``."""
    return [tuple(int(v) for v in row) for row in df[list(subset)].to_numpy()]


def build_stat_index(df: pd.DataFrame, subset: Subset, target_col: str) -> Dict[Cell, dict]:
    """Map each observed ``subset`` cell to its sufficient statistics dict."""
    tab = cell_stats_for_subset(df, subset, target_col)
    keys = tab[list(subset)].to_numpy()
    nn = tab["n"].to_numpy(); mm = tab["mean"].to_numpy(); SS = tab["S"].to_numpy()
    return {tuple(int(v) for v in keys[i]): {"n": int(nn[i]), "mean": float(mm[i]), "S": float(SS[i])}
            for i in range(len(tab))}


def student_params_from_stat(stat: dict, prior) -> dict:
    """Student-t predictive params for one cell's sufficient statistics."""
    return _cells.student_t_params(
        np.array([float(stat["n"])]), np.array([float(stat["mean"])]),
        np.array([float(stat["S"])]), prior,
    )


def logpdf_from_stat(y: np.ndarray, stat: dict, prior) -> np.ndarray:
    """Student-t predictive log-density of ``y`` under one cell's statistics."""
    p = student_params_from_stat(stat, prior)
    return _cells.student_t_logpdf_np(
        y, np.full_like(y, float(p["loc"][0]), dtype=float),
        np.full_like(y, float(p["scale2"][0]), dtype=float),
        np.full_like(y, float(p["df"][0]), dtype=float),
    )


# --------------------------------------------------------------------------- #
# Sparse observed lattice
# --------------------------------------------------------------------------- #
class SparseCube:
    """
    Sparse observed subset-cell lattice.

    Never materializes the Cartesian grid: stores only observed projections
    ``(subset, cell)`` obtained by grouping the training rows, plus their
    sufficient statistics. Lazily cached per subset.
    """

    def __init__(self, df: pd.DataFrame, features: Sequence[str], target: Sequence[str]):
        self.df = df.reset_index(drop=True)
        self.features = list(features)
        self.target = target[0] if isinstance(target, (list, tuple)) else str(target)
        self._cache: Dict[Subset, Dict[Cell, dict]] = {}

    def stats(self, subset: Sequence[str]) -> Dict[Cell, dict]:
        s = tuple(subset)
        if s not in self._cache:
            self._cache[s] = build_stat_index(self.df, s, self.target)
        return self._cache[s]

    def count(self, subset: Sequence[str], cell: Sequence[int]) -> int:
        return int(self.stats(tuple(subset)).get(tuple(cell), {}).get("n", 0))

    def observed_cells(self, subset: Sequence[str], min_support: int = 1) -> Iterable[Tuple[Cell, dict]]:
        for c, st in self.stats(tuple(subset)).items():
            if st["n"] >= min_support:
                yield c, st

    def supported_frontier(self, leaf: Sequence[int], min_support: int,
                           min_order: int, max_order: int) -> List[Tuple[Subset, Cell]]:
        """Maximal supported projections of one full leaf among searched orders."""
        feature_to_val = {f: int(v) for f, v in zip(self.features, leaf)}
        supported: List[Tuple[Subset, Cell]] = []
        for s in powerset(self.features, min_order, max_order):
            c = tuple(feature_to_val[f] for f in s)
            if self.count(s, c) >= min_support:
                supported.append((s, c))
        out: List[Tuple[Subset, Cell]] = []
        sets = [(frozenset(s), s, c) for s, c in supported]
        for fs, s, c in sets:
            if not any(fs < ft for ft, _, _ in sets):
                out.append((s, c))
        return out


# --------------------------------------------------------------------------- #
# Out-of-fold log-scores (leakage-free cell evaluation)
# --------------------------------------------------------------------------- #
def fold_indices(n: int, K: int, seed: int) -> List[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [np.asarray(x, dtype=int) for x in np.array_split(rng.permutation(n), K)]


class OOFLogScoreCache:
    """Lazy out-of-fold Student-t log-density cache for arbitrary subset cells."""

    def __init__(self, df: pd.DataFrame, features: Sequence[str], target: Sequence[str],
                 prior, K: int, seed: int):
        self.df = df.reset_index(drop=True)
        self.features = list(features)
        self.target = target[0] if isinstance(target, (list, tuple)) else str(target)
        self.prior = prior
        self.K = K
        self.seed = seed
        self.folds = fold_indices(len(self.df), K, seed)
        self._logscore: Dict[Subset, np.ndarray] = {}
        self._available: Dict[Subset, np.ndarray] = {}

    def get(self, subset: Sequence[str]) -> Tuple[np.ndarray, np.ndarray]:
        s = tuple(subset)
        if s in self._logscore:
            return self._logscore[s], self._available[s]
        n = len(self.df)
        logs = np.full(n, np.nan, dtype=float)
        avail = np.zeros(n, dtype=bool)
        all_idx = np.arange(n)
        y_all = self.df[self.target].to_numpy(float)
        for fold in self.folds:
            train_idx = np.setdiff1d(all_idx, fold, assume_unique=False)
            stats = build_stat_index(self.df.iloc[train_idx], s, self.target)
            keys = row_keys(self.df.iloc[fold], s)
            hit = np.fromiter((k in stats for k in keys), bool, len(keys))
            if not hit.any():
                continue
            # Gather cell sufficient stats for the whole fold, then ONE vectorized
            # Student-t log-density evaluation (was one SciPy call per row).
            nn = np.array([stats[k]["n"] if h else 1.0 for k, h in zip(keys, hit)], float)
            mm = np.array([stats[k]["mean"] if h else 0.0 for k, h in zip(keys, hit)], float)
            SS = np.array([stats[k]["S"] if h else 0.0 for k, h in zip(keys, hit)], float)
            p = _cells.student_t_params(nn, mm, SS, self.prior)
            lp = _cells.student_t_logpdf_np(y_all[fold], p["loc"], p["scale2"], p["df"])
            fold_arr = np.asarray(fold)
            logs[fold_arr[hit]] = lp[hit]
            avail[fold_arr[hit]] = True
        self._logscore[s] = logs
        self._available[s] = avail
        return logs, avail
