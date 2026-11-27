"""
SubsetMaker: powerset lookup of subset-induced partition cells.

For each non-empty subset of the categorical features, training examples are
grouped by their unique value combination and the Gaussian sufficient
statistics (n, mean, S) are stored per cell, where

    n    = cell size,
    mean = cell sample mean,
    S    = sum of squared deviations = sum_i (y_i - mean)^2.

Each cell is turned into a Student-t predictive *component* via the conjugate
Normal-Inverse-Gamma model in `cells.py` (mode="nig", the default) or into a
plug-in Gaussian component (mode="plugin", the first-version ablation).

Unlike the first version, sparse cells are *kept*, not dropped: the conjugate
prior regularizes them (small cells widen and shrink toward the global mean),
which is exactly where the principled model improves over the plug-in one.
"""

import itertools

import numpy as np
import pandas as pd
import torch

from . import cells as _cells

# Per-cell component parameter columns, in the order the mixture code expects.
_PARAM_KEYS = ("loc", "scale2", "df", "e_sigma2", "var_mu", "n")
_RAVEL_MAX = 1 << 62   # fall back to axis=0 factorization above this key-space size


def _factorize_rows(arr):
    """Integer cell codes for the distinct rows of an integer matrix.

    Returns ``(uniq_rows [C, k] int64, codes [n] int64)`` grouping rows by their
    value combination -- the same partition a ``pandas`` ``groupby`` on the columns
    produces. Uses ``ravel_multi_index`` over the per-column value range (a hash-free
    1-D factorization, no ``axis=0`` sort) when the key space fits in int64, else
    falls back to ``np.unique(axis=0)``.
    """
    arr = np.ascontiguousarray(arr).astype(np.int64)
    if arr.shape[1] == 1:
        uniq, codes = np.unique(arr[:, 0], return_inverse=True)
        return uniq.reshape(-1, 1), np.asarray(codes).reshape(-1)
    base = arr.min(axis=0)
    dims = (arr.max(axis=0) - base + 1).astype(np.int64)
    space = 1
    for d in dims:
        space *= int(d)
    if 0 < space <= _RAVEL_MAX:
        flat = np.ravel_multi_index((arr - base).T, dims)
        uniq_flat, codes = np.unique(flat, return_inverse=True)
        uniq = np.stack(np.unravel_index(uniq_flat, dims), axis=1) + base
        return uniq.astype(np.int64), np.asarray(codes).reshape(-1)
    uniq, codes = np.unique(arr, axis=0, return_inverse=True)
    return uniq.astype(np.int64), np.asarray(codes).reshape(-1)


def _make_frame(cols, uniq, param_stack):
    """Cell-parameter DataFrame indexed by value combination (for vectorized lookup)."""
    idx = (pd.MultiIndex.from_arrays([uniq[:, j] for j in range(uniq.shape[1])])
           if uniq.shape[1] > 1 else pd.Index(uniq[:, 0]))
    return pd.DataFrame(param_stack, columns=list(_PARAM_KEYS), index=idx)


def _frame_from_cells(entry):
    """The lookup entry's cell-parameter frame, built lazily from ``cells`` if absent.

    Subclass makers that populate ``entry['cells']`` but not ``entry['_frame']`` (e.g.
    universe discovery) still get vectorized ``batch_components`` through this path.
    """
    f = entry.get("_frame")
    if f is not None:
        return f
    cells, cols = entry["cells"], entry["cols"]
    if cells:
        keys = list(cells.keys())
        V = np.asarray([cells[k] for k in keys], dtype=float)
        idx = (pd.MultiIndex.from_tuples(keys) if len(cols) > 1
               else pd.Index([k[0] for k in keys]))
        f = pd.DataFrame(V, columns=list(_PARAM_KEYS), index=idx)
    else:
        f = pd.DataFrame(columns=list(_PARAM_KEYS))
    entry["_frame"] = f
    return f


class SubsetMaker:
    """
    Build a powerset lookup table of subset-induced cell components.

    Args:
        df: training DataFrame; feature columns must be integer-coded categoricals.
        subset_features: list of categorical feature column names.
        target: single-element list with the target column name.
        mode: "nig" (conjugate Student-t components, default) or "plugin"
            (Gaussian components; first-version ablation).
        kappa0: NIG prior pseudo-count / shrinkage strength (mode="nig").
        a0: NIG prior shape (mode="nig"); must be > 1.
        prior: optional pre-built `cells.NIGPrior`; overrides kappa0/a0.
        max_order: if set, only include subsets of size <= max_order
            (order-restricted class; |S_k| = sum_{j<=k} C(D, j)).
    """

    def __init__(
        self,
        df: pd.DataFrame,
        subset_features: list,
        target: list,
        mode: str = "nig",
        kappa0: float = 1.0,
        a0: float = 2.0,
        prior=None,
        max_order=None,
        subset_filter=None,
    ):
        if mode not in ("nig", "plugin"):
            raise ValueError("mode must be 'nig' or 'plugin'.")
        if mode == "nig" and prior is None and kappa0 <= 0:
            raise ValueError(
                "mode='nig' requires kappa0 > 0: the NIG prior predictive is "
                "undefined at kappa0=0 (division by zero for unseen cells). "
                "Use mode='plugin' for the plug-in Gaussian cells instead.")
        self.df = df
        self.subset_features = subset_features
        self.target = target
        self.mode = mode
        self.max_order = max_order
        self.subset_filter = subset_filter

        valid_target = df[target[0]].dropna()
        self.fallback_mean = float(valid_target.mean())
        self.fallback_var = float(valid_target.var(ddof=0)) or 1.0

        if prior is None:
            prior = _cells.NIGPrior.empirical_bayes(
                valid_target.values, kappa0=kappa0, a0=a0
            )
        self.prior = prior

        # Fallback component (unseen cell -> prior predictive t_{2 a0}).
        self._fallback = self._component_params(
            n=np.array([0.0]), mean=np.array([self.prior.m0]), S=np.array([0.0])
        )
        self.lookup = self._build_lookup()

    # ------------------------------------------------------------------ #
    def _get_powerset(self) -> list:
        D = len(self.subset_features)
        top = self.max_order if self.max_order is not None else D
        powerset = []
        for r in range(1, min(top, D) + 1):
            powerset += list(itertools.combinations(self.subset_features, r))
        subsets = [list(s) for s in powerset]
        if self.subset_filter is not None:
            subsets = [s for s in subsets if self.subset_filter(tuple(s))]
        return subsets

    def _component_params(self, n, mean, S) -> dict:
        """Map cell sufficient stats to Student-t (or plug-in) component params."""
        if self.mode == "nig":
            return _cells.student_t_params(n, mean, S, self.prior)
        var = np.where(n > 1, S / np.maximum(n - 1, 1), self.fallback_var)
        return _cells.plugin_params(mean, var)

    def _build_lookup(self) -> dict:
        """Group each subset's rows into cells and store their component params.

        Vectorized: rows are factorized to cell codes with `_factorize_rows` and the
        Gaussian sufficient statistics (n, mean, S) are accumulated with `np.bincount`
        (a numerically stable two-pass sum of squared deviations), matching the
        earlier per-subset `groupby().agg()` to float precision. Feature columns must
        be integer-coded (the documented precondition); target NaNs are dropped from
        the statistics exactly as `count`/`mean`/`var` did.
        """
        lookup = {}
        tgt = self.target[0]
        y = self.df[tgt].to_numpy(dtype=float)
        valid = ~np.isnan(y)
        for subset in self._get_powerset():
            uniq, codes = _factorize_rows(self.df[subset].to_numpy())
            C = len(uniq)
            cv, yv = codes[valid], y[valid]
            n = np.bincount(cv, minlength=C).astype(float)
            s = np.bincount(cv, weights=yv, minlength=C)
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = s / n                                 # 0/0 -> NaN (empty cell), as count=0
            dev = yv - mean[cv]
            S = np.bincount(cv, weights=dev * dev, minlength=C)   # stable sum of squared dev

            params = self._component_params(n, mean, S)
            keys = [tuple(int(v) for v in row) for row in uniq]
            cell = {
                k: (
                    float(params["loc"][i]), float(params["scale2"][i]),
                    float(params["df"][i]), float(params["e_sigma2"][i]),
                    float(params["var_mu"][i]), float(n[i]),
                )
                for i, k in enumerate(keys)
            }
            param_stack = np.stack([params["loc"], params["scale2"], params["df"],
                                    params["e_sigma2"], params["var_mu"], n], axis=1).astype(float)
            lookup[tuple(subset)] = {"cols": subset, "cells": cell,
                                     "_frame": _make_frame(subset, uniq, param_stack)}
        return lookup

    @property
    def n_subsets(self) -> int:
        return len(self.lookup)

    @property
    def subsets(self) -> list:
        """List of subset tuples in lookup order (matches the weight vector)."""
        return list(self.lookup.keys())

    # ------------------------------------------------------------------ #
    def batch_components(self, batch_tensor: torch.Tensor):
        """
        Look up component parameters for a batch of integer-coded examples.

        Returns a dict of [B, |S|] float tensors: loc, scale2, df, e_sigma2,
        var_mu, and a [B, |S|] bool `mask` (True where the cell exists).
        Unseen cells get the global prior-predictive component and mask=False.

        Vectorized: each subset's cells are a DataFrame indexed by value combination,
        and the query rows are matched with `MultiIndex.get_indexer` (a hash join)
        instead of a per-row dict lookup.
        """
        batch_df = pd.DataFrame(
            batch_tensor.detach().cpu().numpy(), columns=self.subset_features
        ).astype(int)

        fb = self._fallback
        fbrow = np.array([float(fb["loc"][0]), float(fb["scale2"][0]), float(fb["df"][0]),
                          float(fb["e_sigma2"][0]), float(fb["var_mu"][0]), 0.0])  # cell size 0
        cols = {k: [] for k in _PARAM_KEYS}
        masks = []
        for entry in self.lookup.values():
            frame = _frame_from_cells(entry)
            subcols = entry["cols"]
            if len(subcols) > 1:
                q = pd.MultiIndex.from_frame(batch_df[subcols])
            else:
                q = pd.Index(batch_df[subcols[0]].to_numpy())
            pos = frame.index.get_indexer(q)
            hit = pos >= 0
            V = frame.to_numpy(dtype=float)
            if V.shape[0] == 0:
                gathered = np.tile(fbrow, (len(q), 1))
            else:
                gathered = V[np.where(hit, pos, 0)]
                gathered[~hit] = fbrow
            for j, k in enumerate(_PARAM_KEYS):
                cols[k].append(gathered[:, j])
            masks.append(hit)

        out = {
            k: torch.tensor(np.asarray(v, dtype=np.float32).T) for k, v in cols.items()
        }
        out["mask"] = torch.tensor(np.asarray(masks, dtype=bool).T)
        return out

    def batch_lookup(self, batch_tensor: torch.Tensor):
        """Backward-compatible view: returns (loc, scale2, df, mask)."""
        c = self.batch_components(batch_tensor)
        return c["loc"], c["scale2"], c["df"], c["mask"]
