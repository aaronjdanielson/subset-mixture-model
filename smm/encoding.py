"""
Category encoding with label preservation.

SMM works internally on integer-coded categoricals. This encoder lets users pass
raw string / categorical columns and recovers the original labels for
explanations and the cell browser, so `explain()` shows
("arena=Madison Square Garden", "day=Saturday") rather than (12, 5).

Integer-valued numeric columns are treated as already coded (identity), so
pre-encoded data passes through unchanged. Other numeric columns (e.g. 0.1, 0.9)
are coded like labels, so distinct values stay distinct levels.
"""

import numpy as np
import pandas as pd


def _integer_valued(col):
    v = pd.to_numeric(col, errors="coerce").to_numpy(dtype=float)
    return bool(np.isfinite(v).all() and (v == np.round(v)).all())


class CategoryEncoder:
    def fit(self, df, features):
        self.features = list(features)
        self.categories_ = {}
        self.unseen_code_ = {}
        for f in self.features:
            col = df[f]
            identity = pd.api.types.is_numeric_dtype(col) and _integer_valued(col)
            self.categories_[f] = None if identity else pd.Categorical(col).categories
            # an identity-coded column maps a non-integer value to a code no training row has
            self.unseen_code_[f] = (int(pd.to_numeric(col).max()) + 1 if identity and len(col)
                                    else -1)
        return self

    def transform(self, df):
        """Return a copy of `df` with feature columns integer-coded (unseen -> a code
        that no training row has)."""
        out = df.copy()
        for f in self.features:
            cats = self.categories_[f]
            if cats is None:
                v = pd.to_numeric(out[f], errors="coerce").to_numpy(dtype=float)
                ok = np.isfinite(v) & (v == np.round(v))
                code = np.where(ok, np.where(ok, v, 0).astype(np.int64),
                                getattr(self, "unseen_code_", {}).get(f, -1))
                out[f] = code.astype(int)
            else:
                out[f] = pd.Categorical(df[f], categories=cats).codes.astype(int)
        return out

    def decode(self, feature, code):
        cats = self.categories_[feature]
        code = int(code)
        if cats is None:
            return code
        return cats[code] if 0 <= code < len(cats) else "<unseen>"

    def decode_cell(self, subset, codes):
        """Map a cell's integer codes back to labels for a subset of features."""
        return tuple(self.decode(f, c) for f, c in zip(subset, codes))

    def label(self, subset, codes):
        """Human-readable 'feat=value' tuple for a cell."""
        return tuple(f"{f}={self.decode(f, c)}" for f, c in zip(subset, codes))
