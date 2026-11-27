"""
Flexible priors over feature subsets.

SMM's prior over which subset resolutions matter is human-understandable, so we
expose it as a first-class, chainable object rather than only the scalar
(alpha0, lam). A SubsetPrior yields, for each subset s (a tuple of feature
names): a Dirichlet exponent alpha_s (soft preference) and a keep/drop decision
(hard include/exclude for leakage control and governance).

    prior = (SubsetPrior.order_decay(lam=0.6, strength=0.5)
             .boost_subset(("arena", "day", "month"), factor=4.0)
             .penalize_order_ge(5, factor=0.2)
             .exclude_contains("leaky_feature"))
    model = SMM(features, target, subset_prior=prior)

alpha_s = 1 + strength * base(s) * prod(soft multipliers), and a subset is
dropped from the dictionary if any exclude rule matches or an include_only rule
fails.
"""

import numpy as np


class SubsetPrior:
    def __init__(self):
        self._base = ("order_decay", {"lam": 0.0, "strength": 0.1})
        self._mult = []   # list of (predicate(tuple)->bool, factor)
        self._excl = []   # list of predicate(tuple)->bool  (True => drop)
        self._incl = []   # list of predicate(tuple)->bool  (all must hold to keep)

    # --- base families ------------------------------------------------- #
    @classmethod
    def uniform(cls, strength: float = 0.1):
        p = cls(); p._base = ("uniform", {"strength": strength}); return p

    @classmethod
    def order_decay(cls, lam: float = 0.5, strength: float = 0.1):
        p = cls(); p._base = ("order_decay", {"lam": lam, "strength": strength}); return p

    @classmethod
    def prefer_orders(cls, order_factors: dict, strength: float = 0.5, default: float = 0.0):
        p = cls()
        p._base = ("prefer_orders", {"factors": dict(order_factors),
                                     "strength": strength, "default": default})
        return p

    # --- soft multipliers (chainable) ---------------------------------- #
    def boost_subset(self, subset, factor: float = 5.0):
        S = frozenset(subset)
        self._mult.append((lambda t, S=S: frozenset(t) == S, factor)); return self

    def boost_features(self, features, factor: float = 2.0):
        S = frozenset([features] if isinstance(features, str) else features)
        self._mult.append((lambda t, S=S: S.issubset(frozenset(t)), factor)); return self

    def boost_group_interactions(self, groups, factor: float = 2.0):
        gsets = [frozenset(g) for g in groups]

        def hits(t, gsets=gsets):
            fs = frozenset(t)
            return sum(1 for g in gsets if g & fs) >= 2 and fs.issubset(set().union(*gsets))
        self._mult.append((hits, factor)); return self

    def penalize_order_ge(self, k: int, factor: float = 0.2):
        self._mult.append((lambda t, k=k: len(t) >= k, factor)); return self

    def boost(self, subset_or_features, factor: float = 2.0):
        """Boost an exact subset (tuple of >1 features) or every subset containing
        the given feature(s)."""
        if isinstance(subset_or_features, (tuple, list)) and len(subset_or_features) > 1:
            return self.boost_subset(subset_or_features, factor)
        return self.boost_features(subset_or_features, factor)

    # --- hard masks (chainable) ---------------------------------------- #
    def exclude_contains(self, feature):
        feats = {feature} if isinstance(feature, str) else set(feature)
        self._excl.append(lambda t, F=feats: bool(F & set(t))); return self

    def exclude_order_ge(self, k: int):
        self._excl.append(lambda t, k=k: len(t) >= k); return self

    def include_only(self, predicate):
        self._incl.append(predicate); return self

    # --- realization --------------------------------------------------- #
    def keep(self, subset) -> bool:
        t = tuple(subset)
        if any(e(t) for e in self._excl):
            return False
        return all(h(t) for h in self._incl)

    def _base_value(self, k: int) -> float:
        kind, p = self._base
        if kind == "uniform":
            return p["strength"]
        if kind == "order_decay":
            return p["strength"] * float(np.exp(-p["lam"] * k))
        if kind == "prefer_orders":
            return p["strength"] * p["factors"].get(k, p["default"])
        return 0.1

    def alpha_for(self, subset) -> float:
        t = tuple(subset)
        a = self._base_value(len(t))
        for pred, factor in self._mult:
            if pred(t):
                a *= factor
        return 1.0 + max(a, 0.0)

    def alpha_vector(self, subsets):
        import torch
        return torch.tensor([self.alpha_for(s) for s in subsets], dtype=torch.float32)

    def filter_subsets(self, subsets):
        return [tuple(s) for s in subsets if self.keep(s)]

    def as_filter(self):
        """Return a predicate usable as SubsetMaker(subset_filter=...)."""
        return self.keep
