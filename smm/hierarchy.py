"""
Hierarchical parent-centered cell shrinkage for SMM (experimental).

The default SMM shrinks every cell toward the *global* marginal via one NIG prior.
Hierarchical cells instead shrink each higher-order cell toward its lower-order
*parents*: an order-|s| cell's NIG prior is centered on an inverse-variance mixture
of its immediate order-(|s|-1) parent cells, and its pseudo-count grows with order
so sparse high-order cells lean harder on the parents unless the data support them.

This is a sibling of `SubsetMaker`: it returns the identical component interface
(loc, scale2, df, e_sigma2, var_mu, n, mask), so the existing cross-fitting,
training loss, and predictor all reuse it unchanged. Used by the experimental
`HRSMM`; the default `SMM` is untouched.

Cells are built order by order so each order can reference the already-built
parents. For |s|=1 the parent is the global prior, so order-1 hierarchical cells
are identical to ordinary global-centered SMM cells.
"""

import math
import itertools
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from . import cells as _cells
from .subset_maker import SubsetMaker, _factorize_rows, _make_frame
from .sparse import project_cell


@dataclass
class HierarchicalCellConfig:
    """
    Hyperparameters for hierarchical parent-centered cell shrinkage.

    enabled:            master switch; disabled -> HRSMM uses ordinary SMM cells.
    kappa0:             base NIG pseudo-count kappa_base (shrinkage strength at order 1).
    order_gamma:        kappa_{|s|} = kappa_base * exp(order_gamma * (|s|-1)); >0 shrinks
                        higher-order cells more strongly toward their parents.
    a0:                 NIG shape (>1 for finite prior variance).
    min_parent_support: ignore parent cells with fewer than this many rows.
    parent_policy:      how the supported immediate parents are weighted:
                        "inverse_variance_mixture" (default) uses (n_p + 1) / (V_p + eps);
                        "equal" weights every supported parent equally (ablation of the
                        precision weighting, as in equal-weight multi-parent backoff).
    parent_orders:      only "immediate" (order |s|-1 parents) is implemented.
    eps:                numerical floor for inverse-variance weights.
    pool_location:      center each cell's prior mean on its parents (True) or on the
                        grand mean (False).
    pool_scale:         center each cell's prior variance on its parents' predictive
                        variance plus their disagreement (True) or on the global
                        variance (False). Both False with order_gamma=0 reproduces the
                        ordinary globally centered SMM cells; the two flags separate
                        what the hierarchy borrows (ablation).
    """

    enabled: bool = True
    kappa0: float = 1.0
    order_gamma: float = 0.5
    a0: float = 2.0
    min_parent_support: int = 1
    parent_policy: str = "inverse_variance_mixture"
    parent_orders: str = "immediate"
    eps: float = 1e-9
    pool_location: bool = True
    pool_scale: bool = True


class HierarchicalSubsetMaker(SubsetMaker):
    """SubsetMaker whose cells shrink toward their lower-order parents.

    Constructor mirrors SubsetMaker (so cross-fitting can swap it in); the extra
    ``hierarchy`` config carries the shrinkage hyperparameters.
    """

    def __init__(self, df, subset_features, target, mode="nig", kappa0=1.0, a0=2.0,
                 prior=None, max_order=None, subset_filter=None, hierarchy=None):
        self.hierarchy = hierarchy or HierarchicalCellConfig()
        # These must exist before super().__init__ calls the overridden _build_lookup.
        self.kappa_base = float(self.hierarchy.kappa0)
        self.order_gamma = float(self.hierarchy.order_gamma)
        self._a0 = float(self.hierarchy.a0)
        self.min_parent_support = int(self.hierarchy.min_parent_support)
        self.eps = float(self.hierarchy.eps)
        self.pool_location = bool(getattr(self.hierarchy, "pool_location", True))
        self.pool_scale = bool(getattr(self.hierarchy, "pool_scale", True))
        self.parent_policy = str(getattr(self.hierarchy, "parent_policy",
                                         "inverse_variance_mixture"))
        if self.parent_policy not in ("inverse_variance_mixture", "equal"):
            raise ValueError(f"unknown parent_policy {self.parent_policy!r}")
        self.hier_info = {}          # subset -> {cell: (raw_mean, parent_mean, posterior_mean, n)}
        self._cell_disagreement = {}  # subset -> {cell: standardized parent-child disagreement}
        self._dis_frames = {}         # subset -> Series(disagreement) for vectorized gather
        super().__init__(df, subset_features, target, mode=mode,
                         kappa0=self.hierarchy.kappa0, a0=self.hierarchy.a0,
                         prior=prior, max_order=max_order, subset_filter=subset_filter)

    # ------------------------------------------------------------------ #
    def order_kappa(self, order):
        """Prior pseudo-count for an order-|s| cell: kappa_base * exp(gamma (|s|-1))."""
        return self.kappa_base * math.exp(self.order_gamma * (order - 1))

    def supported_parents(self, subset, cell, lookup=None):
        """Immediate parent cells a cell pools toward, with their unnormalized weights.

        Returns a list of (parent_subset, parent_cell, parent_entry, raw_weight) over
        the order-(|s|-1) sub-subsets whose projected cell is in the dictionary with at
        least `min_parent_support` rows; raw_weight = (n_p + 1) / (V_p + eps), V_p the
        parent's predictive variance (or 1 under parent_policy="equal"). Empty at order 1
        or when no parent qualifies, in which case the cell pools toward the root.
        """
        equal = getattr(self, "parent_policy", "inverse_variance_mixture") == "equal"
        lookup = self.lookup if lookup is None else lookup
        out = []
        if len(subset) == 1:
            return out
        for t in itertools.combinations(subset, len(subset) - 1):
            entry = lookup.get(tuple(t))
            if entry is None:
                continue
            pcell = project_cell(tuple(subset), tuple(cell), tuple(t))
            hit = entry["cells"].get(pcell)
            if hit is None:
                continue
            _loc, _sc, _df, es_t, vm_t, n_t = hit
            if n_t < self.min_parent_support:
                continue
            raw_w = 1.0 if equal else (n_t + 1.0) / ((es_t + vm_t) + self.eps)
            out.append((tuple(t), pcell, hit, raw_w))
        return out

    def _parent_center(self, subset, cell, lookup):
        """Inverse-variance mixture of immediate parent cells -> (m_b, v_b, vmu_b).

        m_b is the parent location, v_b its predictive variance, vmu_b the variance
        of the parent MEAN estimate (for the disagreement feature). Falls back to
        the global prior at order 1 or when no parent cell is supported.
        """
        glob_m = float(self.prior.m0)
        glob_v = float(self.prior.b0) / (self._a0 - 1.0)          # = global variance
        glob_vmu = glob_v / max(self.kappa_base, 1e-9)            # prior Var(mu) of the mean
        parents = (self.supported_parents(subset, cell, lookup)
                   if (self.pool_location or self.pool_scale) else [])
        if not parents:
            return glob_m, glob_v, glob_vmu
        ms, vs, vmus, ws = [], [], [], []
        for _t, _pc, hit, raw_w in parents:
            loc_t, _sc, _df, es_t, vm_t, _n = hit
            ms.append(loc_t); vs.append(es_t + vm_t); vmus.append(vm_t)  # es+vm = predictive var
            ws.append(raw_w)
        w = np.asarray(ws); w = w / w.sum()
        ms = np.asarray(ms); vs = np.asarray(vs); vmus = np.asarray(vmus)
        m_b = float((w * ms).sum())
        v_b = float((w * (vs + (ms - m_b) ** 2)).sum())           # law of total variance
        vmu_b = float((w * (vmus + (ms - m_b) ** 2)).sum())       # variance of the parent mean
        if not self.pool_location:                                # ablation: global center
            m_b, vmu_b = glob_m, glob_vmu
        if not self.pool_scale:                                   # ablation: global scale
            v_b = glob_v
        return m_b, v_b, vmu_b

    def _build_lookup(self):
        lookup = {}
        tgt = self.target[0]
        y = self.df[tgt].to_numpy(dtype=float)
        valid = ~np.isnan(y)
        by_order = defaultdict(list)
        for s in self._get_powerset():
            by_order[len(s)].append(s)

        for order in sorted(by_order):
            kappa = self.order_kappa(order)
            for subset in by_order[order]:
                uniq, codes = _factorize_rows(self.df[list(subset)].to_numpy())
                C = len(uniq)
                cv, yv = codes[valid], y[valid]
                n = np.bincount(cv, minlength=C).astype(float)
                s = np.bincount(cv, weights=yv, minlength=C)
                with np.errstate(invalid="ignore", divide="ignore"):
                    mean = s / n
                dev = yv - mean[cv]
                S = np.bincount(cv, weights=dev * dev, minlength=C)
                keys = [tuple(int(v) for v in row) for row in uniq]

                m0 = np.empty(C); vb = np.empty(C); vmu_b = np.empty(C)
                for i, key in enumerate(keys):
                    m0[i], vb[i], vmu_b[i] = self._parent_center(subset, key, lookup)
                b0 = (self._a0 - 1.0) * vb
                params = _cells.student_t_params_from_arrays(n, mean, S, m0, kappa, self._a0, b0)
                # standardized parent-child disagreement d = |m - m_par| / sqrt(Var(mu)+Var(mu_par))
                dis = np.abs(params["loc"] - m0) / np.sqrt(params["var_mu"] + vmu_b + self.eps)

                cell = {}; info = {}; dmap = {}
                for i, k in enumerate(keys):
                    cell[k] = (float(params["loc"][i]), float(params["scale2"][i]),
                               float(params["df"][i]), float(params["e_sigma2"][i]),
                               float(params["var_mu"][i]), float(n[i]))
                    info[k] = (float(mean[i]), float(m0[i]), float(params["loc"][i]), int(n[i]))
                    dmap[k] = float(dis[i])
                param_stack = np.stack([params["loc"], params["scale2"], params["df"],
                                        params["e_sigma2"], params["var_mu"], n], axis=1).astype(float)
                lookup[tuple(subset)] = {"cols": list(subset), "cells": cell,
                                         "_frame": _make_frame(list(subset), uniq, param_stack)}
                self.hier_info[tuple(subset)] = info
                self._cell_disagreement[tuple(subset)] = dmap
                dis_idx = (pd.MultiIndex.from_arrays([uniq[:, j] for j in range(uniq.shape[1])])
                           if uniq.shape[1] > 1 else pd.Index(uniq[:, 0]))
                self._dis_frames[tuple(subset)] = pd.Series(dis.astype(float), index=dis_idx)
        return lookup

    def batch_components(self, batch_tensor):
        """SubsetMaker.batch_components plus a [B, S] ``disagreement`` tensor
        (standardized parent-child disagreement per active cell; 0 for unmatched)."""
        out = super().batch_components(batch_tensor)
        batch_df = pd.DataFrame(batch_tensor.detach().cpu().numpy(),
                                columns=self.subset_features).astype(int)
        cols = []
        for subset, entry in self.lookup.items():            # same order as super()'s loop
            ser = self._dis_frames.get(subset)
            subcols = entry["cols"]
            if ser is None or len(ser) == 0:
                cols.append(np.zeros(len(batch_df))); continue
            if len(subcols) > 1:
                q = pd.MultiIndex.from_frame(batch_df[subcols])
            else:
                q = pd.Index(batch_df[subcols[0]].to_numpy())
            pos = ser.index.get_indexer(q)
            hit = pos >= 0
            sv = ser.to_numpy()
            cols.append(np.where(hit, sv[np.where(hit, pos, 0)], 0.0))    # 0 for unmatched
        out["disagreement"] = torch.tensor(np.asarray(cols, dtype=np.float32).T)
        return out
