"""
Category encoding with label preservation.

SMM works internally on integer-coded categoricals. This encoder lets users pass
raw string / categorical columns and recovers the original labels for
explanations and the cell browser, so `explain()` shows
("arena=Madison Square Garden", "day=Saturday") rather than (12, 5).

Integer-valued numeric columns with values in [-2^31, 2^31) are treated as already
coded (identity), so pre-encoded data passes through unchanged. Other numeric columns
(e.g. 0.1, 0.9, or large integer IDs such as 2^53 + 1) are coded like labels, so
distinct values stay distinct levels and keep their labels.

In a label-coded column a missing value (None, NaN, pd.NA) is a level of its own,
coded len(categories) and labelled "<missing>", while a value not seen in `fit` is
coded -1, which no training row has. An unseen value therefore matches no cell, even
when the training data contain missing values. (A column with missing values is
never identity-coded.)
"""

import numpy as np
import pandas as pd


_ID_LIMIT = 2 ** 31          # identity codes lie in [-_ID_LIMIT, _ID_LIMIT)


def _exact_int(col):
    return pd.api.types.is_integer_dtype(col) or pd.api.types.is_bool_dtype(col)


def _identity_ok(col):
    """True if `col` can be used as already-coded: numeric, no missing values, integer
    valued, and inside the identity range. Integer columns are checked in their own
    dtype (a float conversion would merge integers above 2^53)."""
    if not pd.api.types.is_numeric_dtype(col) or col.isna().any():
        return False
    if len(col) == 0:
        return True
    if _exact_int(col):
        return bool(col.min() >= -_ID_LIMIT and col.max() < _ID_LIMIT)
    v = col.to_numpy(dtype=float)
    return bool(np.isfinite(v).all() and (v == np.round(v)).all()
                and (np.abs(v) < _ID_LIMIT).all())


def _identity_codes(col, unseen):
    """int64 codes of an identity-coded column; values that are not integers inside the
    identity range get `unseen`."""
    if _exact_int(col) and not col.isna().any():
        v = col.to_numpy()
        ok = (v >= -_ID_LIMIT) & (v < _ID_LIMIT)
        return np.where(ok, v, 0).astype(np.int64) * ok + np.int64(unseen) * ~ok
    v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(v) & (v == np.round(v)) & (np.abs(v) < _ID_LIMIT)
    return np.where(ok, np.where(ok, v, 0).astype(np.int64), np.int64(unseen))


class CategoryEncoder:
    def fit(self, df, features):
        self.features = list(features)
        self.categories_ = {}
        self.unseen_code_ = {}
        for f in self.features:
            col = df[f]
            identity = _identity_ok(col)
            self.categories_[f] = None if identity else pd.Categorical(col).categories
            # an identity-coded column maps any other value to a code no training row has
            self.unseen_code_[f] = int(col.max()) + 1 if identity and len(col) else -1
        return self

    def transform(self, df):
        """Return a copy of `df` with feature columns integer-coded (unseen -> a code
        that no training row has)."""
        out = df.copy()
        for f in self.features:
            cats = self.categories_[f]
            if cats is None:
                out[f] = _identity_codes(out[f], getattr(self, "unseen_code_", {}).get(f, -1))
            else:
                codes = pd.Categorical(df[f], categories=cats).codes.astype(int)
                # pandas codes missing and unseen values alike as -1: give missing
                # values their own level so that unseen values cannot match them
                out[f] = np.where(df[f].isna().to_numpy(), len(cats), codes)
        return out

    def decode(self, feature, code):
        cats = self.categories_[feature]
        code = int(code)
        if cats is None:
            return code
        if code == len(cats):
            return "<missing>"
        return cats[code] if 0 <= code < len(cats) else "<unseen>"

    def decode_cell(self, subset, codes):
        """Map a cell's integer codes back to labels for a subset of features."""
        return tuple(self.decode(f, c) for f, c in zip(subset, codes))

    def label(self, subset, codes):
        """Human-readable 'feat=value' tuple for a cell."""
        return tuple(f"{f}={self.decode(f, c)}" for f, c in zip(subset, codes))
