"""
Category encoding with label preservation.

SMM works internally on integer-coded categoricals. This encoder lets users pass
raw string / categorical columns and recovers the original labels for
explanations and the cell browser, so `explain()` shows
("arena=Madison Square Garden", "day=Saturday") rather than (12, 5).

Numeric columns are treated as already coded (identity), so pre-encoded data
passes through unchanged.
"""

import pandas as pd


class CategoryEncoder:
    def fit(self, df, features):
        self.features = list(features)
        self.categories_ = {}
        for f in self.features:
            col = df[f]
            self.categories_[f] = (None if pd.api.types.is_numeric_dtype(col)
                                   else pd.Categorical(col).categories)
        return self

    def transform(self, df):
        """Return a copy of `df` with feature columns integer-coded (unseen -> -1)."""
        out = df.copy()
        for f in self.features:
            cats = self.categories_[f]
            if cats is None:
                out[f] = pd.to_numeric(out[f]).astype(int)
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
