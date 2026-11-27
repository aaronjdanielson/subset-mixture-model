"""
Universe-Discovery SMM: optional model-space exploration for SMM.

This module adds a performance-oriented discovery layer without changing the
standard :class:`SMM` estimator.  The goal is to learn a tractable component
universe before the final MAP fit:

    low-order base subsets
    + promoted high-order subsets
    + selected high-order exception cells.

The final estimator is still an SMM: a global simplex over Student-t predictive
components trained with the same cross-fitted negative log-posterior used by the
base package.  Universe discovery is deliberately separated from ``SMM`` so the
original behavior remains unchanged and can be used as a baseline in ablations.

Typical use
-----------

    from subset_mixture_model import UniverseDiscoverySMM, UniverseDiscoveryConfig

    cfg = UniverseDiscoveryConfig(base_order=2, max_order=5, max_exceptions=250)
    model = UniverseDiscoverySMM(features, target="y", discovery=cfg).fit(train, val)
    model.exception_table()
    model.component_table()
    model.discovery_report()

The implementation emphasizes correctness and inspectability over maximum speed.
For large problems, candidate generation can be replaced by a bitset / Apriori
backend later without changing the public estimator API.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from . import cells as _cells
from .encoding import CategoryEncoder
from .laplace import compute_posterior_covariance, predict_with_uncertainty
from .model import SubsetWeightsModel, subset_mixture_neg_log_posterior
from .predictor import SubsetMixturePredictor
from .smm import SMM
from .subset_maker import SubsetMaker

# Reusable sparse observed-lattice machinery lives in smm.sparse (retained for
# future hierarchical-shrinkage features). Imported with the historical private
# names so the discovery code below is unchanged.
from .sparse import (
    Subset, Cell, SparseCube, OOFLogScoreCache,
    powerset as _powerset,
    cell_stats_for_subset as _cell_stats_for_subset,
    build_stat_index as _build_stat_index,
    row_keys as _row_keys,
    subset_parent_subsets as _subset_parent_subsets,
    project_cell as _project_cell,
    fold_indices as _fold_indices,
    student_params_from_stat as _student_params_from_stat,
    logpdf_from_stat as _logpdf_from_stat,
)


# --------------------------------------------------------------------------- #
# Configuration and metadata
# --------------------------------------------------------------------------- #
@dataclass
class UniverseDiscoveryConfig:
    """
    Hyperparameters for Universe-Discovery SMM.

    Parameters
    ----------
    base_order:
        All subset components with ``1 <= |s| <= base_order`` are always kept.
        This is the robust low-order SMM backbone.
    max_order:
        Maximum interaction order searched for promoted subsets / exceptions.
    min_support:
        Minimum training count required for a high-order candidate cell.
    max_candidates:
        Hard cap on candidate cells scored.  Candidates are pre-ranked by a
        cheap residual-lift proxy when this cap is active.
    max_exceptions:
        Maximum number of selected high-order exception cells.
    max_promoted_subsets:
        Maximum number of high-order whole-subset components promoted.
    lambda_cell, lambda_order, bic_gamma:
        Penalties in the candidate utility
        ``U = gain - lambda_cell - lambda_order*(order-base_order)
             - 0.5*bic_gamma*d_eff*log(n)``.
    effect_threshold, min_effect_prob:
        Optional posterior-effect filter.  Set ``min_effect_prob=0`` to disable.
    promote_subsets:
        Whether broad evidence can promote an entire high-order subset, not just
        individual exception cells.
    subset_utility_threshold, subset_coverage_threshold:
        Broad subset promotion thresholds.
    parent_policy:
        ``"best_oof_logscore"`` chooses the lower-order parent with the best
        out-of-fold log score on the candidate rows.  ``"max_support"`` chooses
        the supported parent with largest count in full data.
    candidate_strategy:
        ``"all_observed"`` groups every searched subset. ``"frontier"`` keeps
        only cells that are maximal supported rollback cells among the searched
        orders.  The latter is a more aggressive support-frontier search.
    validation_gate:
        If a validation set is provided, use the discovered model only when it
        improves validation NLL over the low-order base by ``min_val_improvement``.
    prune_unused, prune_weight_floor:
        After the MAP fit, recognize and prune components (exception cells or
        promoted subsets) that the mixture leaves *unused* -- global simplex
        weight ``theta_m`` below ``prune_weight_floor`` -- and refit the smaller
        universe.  Global (not realized) weight is used so that a rare exception,
        active on few rows but important where it fires, is not pruned.  The
        low-order base subsets are never pruned.  ``prune_unused=False`` keeps
        every discovered component.
    backward_prune, backward_drop_tol:
        Optional validation-gated greedy backward deletion (paper Alg. 1, steps
        648--649): delete exceptions / promoted subsets whose removal does not
        worsen validation NLL by more than ``backward_drop_tol``, refitting after
        each deletion.  Requires a validation set; off by default because it
        refits once per deletion candidate.
    """

    base_order: int = 2
    max_order: int = 5
    min_support: int = 3
    max_candidates: int = 50_000
    max_exceptions: int = 250
    max_promoted_subsets: int = 25
    lambda_cell: float = 0.0
    lambda_order: float = 0.0
    bic_gamma: float = 0.0
    effect_threshold: float = 0.0
    min_effect_prob: float = 0.0
    promote_subsets: bool = True
    subset_utility_threshold: float = 0.0
    subset_coverage_threshold: float = 0.05
    parent_policy: str = "best_oof_logscore"
    candidate_strategy: str = "all_observed"
    validation_gate: bool = True
    min_val_improvement: float = 0.0
    prune_unused: bool = True
    prune_weight_floor: float = 1e-4
    backward_prune: bool = False
    backward_drop_tol: float = 0.0
    random_state: int = 0


@dataclass(frozen=True)
class ComponentSpec:
    """A final MAP component: either a full subset component or an exception cell."""

    kind: str  # "subset" or "exception"
    subset: Subset
    cell: Optional[Cell] = None
    source: str = "base"  # base, promoted, exception
    parent_subset: Optional[Subset] = None
    parent_cell: Optional[Cell] = None
    support: int = 0
    gain: float = 0.0
    utility: float = 0.0
    effect_prob: float = np.nan

    @property
    def order(self) -> int:
        return len(self.subset)

    @property
    def label(self) -> str:
        if self.kind == "subset":
            return "{" + ",".join(self.subset) + "}"
        return "{" + ",".join(self.subset) + "}=" + str(self.cell)


@dataclass
class CandidateCell:
    """A high-order observed cell considered during universe discovery."""

    subset: Subset
    cell: Cell
    support: int
    mean: float
    S: float
    parent_subset: Optional[Subset] = None
    parent_cell: Optional[Cell] = None
    parent_support: int = 0
    gain: float = 0.0
    utility: float = 0.0
    effect_prob: float = np.nan
    n_scored: int = 0

    @property
    def order(self) -> int:
        return len(self.subset)




# --------------------------------------------------------------------------- #
# Final discovered component maker
# --------------------------------------------------------------------------- #
class DiscoveredUniverseMaker:
    """
    Component maker for base/promoted subsets plus exception cells.

    It implements the small interface expected by ``SubsetMixturePredictor`` and
    the training loss: ``subsets``, ``batch_components``, ``_fallback``, ``prior``.
    """

    def __init__(
        self,
        df: pd.DataFrame,
        subset_features: Sequence[str],
        target: Sequence[str],
        components: Sequence[ComponentSpec],
        mode: str = "nig",
        kappa0: float = 1.0,
        a0: float = 2.0,
        prior=None,
    ):
        if mode not in ("nig", "plugin"):
            raise ValueError("mode must be 'nig' or 'plugin'.")
        if mode == "nig" and prior is None and kappa0 <= 0:
            raise ValueError("mode='nig' requires kappa0 > 0; use mode='plugin' for plug-in cells.")
        self.df = df.reset_index(drop=True)
        self.subset_features = list(subset_features)
        self.target = [target] if isinstance(target, str) else list(target)
        self.mode = mode
        self.components = list(components)

        valid_target = self.df[self.target[0]].dropna()
        self.fallback_mean = float(valid_target.mean())
        self.fallback_var = float(valid_target.var(ddof=0)) or 1.0
        if prior is None:
            prior = _cells.NIGPrior.empirical_bayes(valid_target.values, kappa0=kappa0, a0=a0)
        self.prior = prior
        self._fallback = self._component_params(np.array([0.0]), np.array([self.prior.m0]), np.array([0.0]))
        self.lookup = self._build_lookup()

    @property
    def n_subsets(self) -> int:
        return len(self.components)

    @property
    def subsets(self) -> List[Subset]:
        # Existing diagnostics and predictor expect one tuple per component.
        return [c.subset for c in self.components]

    def component_labels(self) -> List[str]:
        return [c.label for c in self.components]

    def _component_params(self, n, mean, S) -> dict:
        if self.mode == "nig":
            return _cells.student_t_params(n, mean, S, self.prior)
        var = np.where(n > 1, S / np.maximum(n - 1, 1), self.fallback_var)
        return _cells.plugin_params(mean, var)

    def _build_lookup(self) -> Dict[Subset, dict]:
        lookup: Dict[Subset, dict] = {}
        target_col = self.target[0]
        unique_subsets = sorted({tuple(c.subset) for c in self.components}, key=lambda s: (len(s), s))
        for subset in unique_subsets:
            tab = _cell_stats_for_subset(self.df, subset, target_col)
            n = tab["n"].to_numpy(dtype=float)
            mean = tab["mean"].to_numpy(dtype=float)
            S = tab["S"].to_numpy(dtype=float)
            params = self._component_params(n, mean, S)
            keys = [tuple(int(v) for v in row) for row in tab[list(subset)].to_numpy()]
            cells = {
                k: (
                    float(params["loc"][i]),
                    float(params["scale2"][i]),
                    float(params["df"][i]),
                    float(params["e_sigma2"][i]),
                    float(params["var_mu"][i]),
                    float(n[i]),
                )
                for i, k in enumerate(keys)
            }
            lookup[subset] = {"cols": list(subset), "cells": cells}
        return lookup

    def batch_components(self, batch_tensor: torch.Tensor):
        batch_df = pd.DataFrame(batch_tensor.detach().cpu().numpy(), columns=self.subset_features).astype(int)
        fb = self._fallback
        fb0 = (
            float(fb["loc"][0]),
            float(fb["scale2"][0]),
            float(fb["df"][0]),
            float(fb["e_sigma2"][0]),
            float(fb["var_mu"][0]),
            0.0,
        )
        cols = {"loc": [], "scale2": [], "df": [], "e_sigma2": [], "var_mu": [], "n": []}
        masks: List[List[bool]] = []
        for spec in self.components:
            entry = self.lookup[spec.subset]
            cell_lookup = entry["cells"]
            row_keys = [tuple(int(v) for v in row) for row in batch_df[list(spec.subset)].to_numpy()]
            loc: List[float] = []
            sc: List[float] = []
            dfree: List[float] = []
            es: List[float] = []
            vm: List[float] = []
            nn: List[float] = []
            msk: List[bool] = []
            for key in row_keys:
                active = True
                if spec.kind == "exception":
                    active = key == spec.cell
                hit = cell_lookup.get(key) if active else None
                if hit is not None:
                    loc.append(hit[0]); sc.append(hit[1]); dfree.append(hit[2])
                    es.append(hit[3]); vm.append(hit[4]); nn.append(hit[5]); msk.append(True)
                else:
                    loc.append(fb0[0]); sc.append(fb0[1]); dfree.append(fb0[2])
                    es.append(fb0[3]); vm.append(fb0[4]); nn.append(fb0[5]); msk.append(False)
            cols["loc"].append(loc); cols["scale2"].append(sc); cols["df"].append(dfree)
            cols["e_sigma2"].append(es); cols["var_mu"].append(vm); cols["n"].append(nn)
            masks.append(msk)
        out = {k: torch.tensor(np.asarray(v, dtype=np.float32).T) for k, v in cols.items()}
        out["mask"] = torch.tensor(np.asarray(masks, dtype=bool).T)
        return out


# --------------------------------------------------------------------------- #
# Cross-fitted tensors for a discovered component universe
# --------------------------------------------------------------------------- #
def fallback_tuple(maker: DiscoveredUniverseMaker):
    fb = maker._fallback
    return (float(fb["loc"][0]), float(fb["scale2"][0]), float(fb["df"][0]))


def crossfit_universe_components(
    df: pd.DataFrame,
    subset_features: Sequence[str],
    target: Sequence[str],
    components: Sequence[ComponentSpec],
    K: int = 5,
    seed: int = 0,
    mode: str = "nig",
    kappa0: float = 1.0,
    a0: float = 2.0,
):
    df = df.reset_index(drop=True)
    n = len(df)
    full = DiscoveredUniverseMaker(
        df, subset_features, target, components, mode=mode, kappa0=kappa0, a0=a0
    )
    M = full.n_subsets
    loc = torch.zeros(n, M)
    scale2 = torch.zeros(n, M)
    dfree = torch.zeros(n, M)
    mask = torch.zeros(n, M, dtype=torch.bool)
    all_idx = np.arange(n)
    for fold in _fold_indices(n, K, seed):
        train_idx = np.setdiff1d(all_idx, fold, assume_unique=False)
        maker = DiscoveredUniverseMaker(
            df.iloc[train_idx], subset_features, target, components,
            mode=mode, prior=full.prior,
        )
        x_held = torch.tensor(df.iloc[fold][list(subset_features)].to_numpy())
        comp = maker.batch_components(x_held)
        fidx = torch.as_tensor(fold, dtype=torch.long)
        loc[fidx] = comp["loc"]
        scale2[fidx] = comp["scale2"]
        dfree[fidx] = comp["df"]
        mask[fidx] = comp["mask"]
    y = torch.tensor(df[target[0] if isinstance(target, (list, tuple)) else target].to_numpy(dtype=np.float32))
    return {
        "loc": loc,
        "scale2": scale2,
        "df": dfree,
        "mask": mask,
        "y": y,
        "subsets": full.subsets,
        "components": list(components),
        "full_maker": full,
        "fallback": fallback_tuple(full),
    }


# --------------------------------------------------------------------------- #
# Discovery scoring
# --------------------------------------------------------------------------- #
def _mixture_mean_from_cf(cf: dict, weights: torch.Tensor) -> np.ndarray:
    loc = cf["loc"].detach().cpu().numpy()
    mask = cf["mask"].detach().cpu().numpy()
    w = weights.detach().cpu().numpy()[None, :] * mask
    z = w.sum(axis=1, keepdims=True)
    z = np.where(z > 0, z, 1.0)
    return (loc * (w / z)).sum(axis=1)


def _cheap_candidate_proxy(df: pd.DataFrame, subset: Subset, cell: Cell, residuals: np.ndarray) -> float:
    mask = np.ones(len(df), dtype=bool)
    for f, v in zip(subset, cell):
        mask &= (df[f].to_numpy() == int(v))
    if mask.sum() == 0:
        return 0.0
    r = residuals[mask]
    return float(mask.sum() * abs(np.nanmean(r)) / (np.nanstd(residuals) + 1e-9))


def _effect_probability(high_stat: dict, parent_stat: Optional[dict], prior, delta: float) -> float:
    if parent_stat is None:
        parent_stat = {"n": 0, "mean": prior.m0, "S": 0.0}
    hp = _student_params_from_stat(high_stat, prior)
    pp = _student_params_from_stat(parent_stat, prior)
    diff = float(hp["loc"][0] - pp["loc"][0])
    sd = math.sqrt(max(float(hp["var_mu"][0] + pp["var_mu"][0]), 1e-12))
    try:
        from scipy.stats import norm
        return float(norm.sf((delta - abs(diff)) / sd))
    except Exception:
        # Conservative logistic-ish fallback if scipy is unavailable.
        z = (abs(diff) - delta) / sd
        return float(1.0 / (1.0 + math.exp(-z)))


def generate_candidate_cells(
    df: pd.DataFrame,
    features: Sequence[str],
    target: Sequence[str],
    residuals: np.ndarray,
    cube: SparseCube,
    cfg: UniverseDiscoveryConfig,
) -> List[CandidateCell]:
    target_col = target[0] if isinstance(target, (list, tuple)) else str(target)
    candidates: Dict[Tuple[Subset, Cell], CandidateCell] = {}
    min_order = cfg.base_order + 1
    max_order = min(cfg.max_order, len(features))
    if cfg.candidate_strategy not in ("all_observed", "frontier"):
        raise ValueError("candidate_strategy must be 'all_observed' or 'frontier'.")

    if cfg.candidate_strategy == "frontier":
        # Generate maximal supported rollback cells from each observed full leaf.
        full_keys = df[list(features)].drop_duplicates().to_numpy()
        for leaf in full_keys:
            for subset, cell in cube.supported_frontier(leaf, cfg.min_support, min_order, max_order):
                st = cube.stats(subset).get(cell)
                if st is None:
                    continue
                candidates[(subset, cell)] = CandidateCell(
                    subset=subset, cell=cell, support=int(st["n"]), mean=float(st["mean"]), S=float(st["S"])
                )
    else:
        for subset in _powerset(features, min_order, max_order):
            for cell, st in cube.observed_cells(subset, min_support=cfg.min_support):
                candidates[(subset, cell)] = CandidateCell(
                    subset=subset, cell=cell, support=int(st["n"]), mean=float(st["mean"]), S=float(st["S"])
                )

    out = list(candidates.values())
    if len(out) > cfg.max_candidates:
        scored = [(_cheap_candidate_proxy(df, c.subset, c.cell, residuals), c) for c in out]
        scored.sort(key=lambda x: x[0], reverse=True)
        out = [c for _, c in scored[: cfg.max_candidates]]
    return out


def score_candidates(
    df: pd.DataFrame,
    features: Sequence[str],
    target: Sequence[str],
    candidates: Sequence[CandidateCell],
    cube: SparseCube,
    prior,
    cfg: UniverseDiscoveryConfig,
    K: int,
    seed: int,
) -> List[CandidateCell]:
    if not candidates:
        return []
    target_col = target[0] if isinstance(target, (list, tuple)) else str(target)
    y = df[target_col].to_numpy(float)
    oof = OOFLogScoreCache(df, features, target, prior=prior, K=K, seed=seed)

    # Precompute cell -> row-index groups once per subset (one pass), so a
    # candidate's rows are a dict lookup instead of an O(n) scan per candidate.
    row_index_cache: Dict[Subset, dict] = {}
    _EMPTY = np.empty(0, dtype=int)

    def rows_for(subset: Subset, cell: Cell) -> np.ndarray:
        if subset not in row_index_cache:
            raw = df.groupby(list(subset), sort=False).indices
            single = len(subset) == 1
            row_index_cache[subset] = {
                ((int(k),) if single else tuple(int(x) for x in k)): v
                for k, v in raw.items()
            }
        return row_index_cache[subset].get(tuple(int(v) for v in cell), _EMPTY)

    scored: List[CandidateCell] = []
    logn = math.log(max(len(df), 2))
    for cand in candidates:
        idx = rows_for(cand.subset, cand.cell)
        if idx.size < cfg.min_support:
            continue
        high_logs, high_avail = oof.get(cand.subset)
        parent_options = _subset_parent_subsets(cand.subset, cfg.base_order)
        best_parent: Optional[Subset] = None
        best_parent_cell: Optional[Cell] = None
        best_parent_score = -np.inf
        best_parent_logs = None
        best_parent_stat = None
        for psubset in parent_options:
            pcell = _project_cell(cand.subset, cand.cell, psubset)
            pst = cube.stats(psubset).get(pcell)
            if pst is None or pst["n"] <= 0:
                continue
            plogs, pavail = oof.get(psubset)
            valid = np.isfinite(plogs[idx]) & pavail[idx]
            if valid.sum() == 0:
                continue
            if cfg.parent_policy == "max_support":
                score = float(pst["n"])
            else:
                score = float(np.nanmean(plogs[idx][valid]))
            if score > best_parent_score:
                best_parent_score = score
                best_parent = psubset
                best_parent_cell = pcell
                best_parent_logs = plogs
                best_parent_stat = pst
        if best_parent is None or best_parent_logs is None:
            # No valid parent: compare against global prior predictive.
            p0 = {"n": 0, "mean": prior.m0, "S": 0.0}
            parent_lp = _logpdf_from_stat(y[idx], p0, prior)
        else:
            parent_lp = best_parent_logs[idx]
        high_lp = high_logs[idx]
        valid = np.isfinite(high_lp) & np.isfinite(parent_lp) & high_avail[idx]
        if valid.sum() == 0:
            gain = 0.0
        else:
            gain = float(np.sum(high_lp[valid] - parent_lp[valid]))
        high_stat = {"n": cand.support, "mean": cand.mean, "S": cand.S}
        effect_prob = _effect_probability(high_stat, best_parent_stat, prior, cfg.effect_threshold)
        utility = (
            gain
            - cfg.lambda_cell
            - cfg.lambda_order * max(cand.order - cfg.base_order, 0)
            - 0.5 * cfg.bic_gamma * 1.0 * logn
        )
        if cfg.min_effect_prob > 0 and effect_prob < cfg.min_effect_prob:
            utility = min(utility, -abs(utility) - 1e-12)
        scored.append(
            CandidateCell(
                subset=cand.subset,
                cell=cand.cell,
                support=cand.support,
                mean=cand.mean,
                S=cand.S,
                parent_subset=best_parent,
                parent_cell=best_parent_cell,
                parent_support=int(best_parent_stat["n"]) if best_parent_stat else 0,
                gain=gain,
                utility=utility,
                effect_prob=effect_prob,
                n_scored=int(valid.sum()),
            )
        )
    scored.sort(key=lambda c: c.utility, reverse=True)
    return scored


def select_universe(
    scored: Sequence[CandidateCell],
    features: Sequence[str],
    cfg: UniverseDiscoveryConfig,
    n_rows: int,
) -> Tuple[List[Subset], List[CandidateCell]]:
    """Choose broad promoted subsets and local exception cells."""
    positive = [c for c in scored if c.utility > 0]
    promoted: List[Subset] = []
    used_exception_keys = set()
    if cfg.promote_subsets and positive:
        by_subset: Dict[Subset, List[CandidateCell]] = {}
        for c in positive:
            by_subset.setdefault(c.subset, []).append(c)
        subset_rows = []
        for s, cells in by_subset.items():
            util = float(sum(max(c.utility, 0.0) for c in cells))
            # Coverage approximated by summed support capped at n; avoids expensive unions.
            cov = min(1.0, float(sum(c.support for c in cells)) / max(n_rows, 1))
            subset_rows.append((util, cov, s, cells))
        subset_rows.sort(key=lambda x: x[0], reverse=True)
        for util, cov, s, cells in subset_rows:
            if len(promoted) >= cfg.max_promoted_subsets:
                break
            if util >= cfg.subset_utility_threshold and cov >= cfg.subset_coverage_threshold:
                promoted.append(s)
                for c in cells:
                    used_exception_keys.add((c.subset, c.cell))
    exceptions: List[CandidateCell] = []
    for c in positive:
        if len(exceptions) >= cfg.max_exceptions:
            break
        # If a whole subset is promoted, its cells are already represented by the subset component.
        if (c.subset, c.cell) in used_exception_keys:
            continue
        exceptions.append(c)
    return promoted, exceptions


# --------------------------------------------------------------------------- #
# Estimator
# --------------------------------------------------------------------------- #
def _component_alpha_vector(
    components: Sequence[ComponentSpec],
    alpha0: float,
    lam: float,
    exception_alpha0: float,
    exception_lam: float,
):
    vals = []
    for c in components:
        if c.kind == "exception":
            vals.append(1.0 + exception_alpha0 * math.exp(-exception_lam * c.order))
        else:
            vals.append(1.0 + alpha0 * math.exp(-lam * c.order))
    return torch.tensor(vals, dtype=torch.float32)


def _fit_weight_model(cf: dict, alpha, epochs: int, lr: float, patience: int, seed: int, val_comp=None):
    torch.manual_seed(seed)
    model = SubsetWeightsModel(len(cf["subsets"]))
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    def loss_fn():
        return subset_mixture_neg_log_posterior(
            model(), cf["y"], cf["loc"], cf["scale2"], cf["df"],
            mask=cf["mask"], alpha=alpha, fallback=cf["fallback"], reduction="mean"
        )

    best = (float("inf"), None)
    bad = 0
    for _ in range(epochs):
        opt.zero_grad(); loss = loss_fn(); loss.backward(); opt.step()
        if val_comp is not None:
            vc, yv = val_comp
            with torch.no_grad():
                monitor = float(subset_mixture_neg_log_posterior(
                    model(), yv, vc["loc"], vc["scale2"], vc["df"],
                    mask=vc["mask"], alpha=1.0, reduction="mean").item())
        else:
            monitor = float(loss.item())
        if monitor < best[0] - 1e-6:
            best = (monitor, {k: v.clone() for k, v in model.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best[1] is not None:
        model.load_state_dict(best[1])
    return model


class UniverseDiscoverySMM:
    """
    Scikit-learn-style estimator for Universe-Discovery SMM.

    ``SMM`` itself is not modified.  This class fits a low-order base SMM,
    discovers a candidate component universe from the sparse observed lattice,
    and then fits a final MAP SMM over that discovered universe.
    """

    def __init__(
        self,
        features,
        target,
        discovery: Optional[UniverseDiscoveryConfig] = None,
        mode: str = "nig",
        kappa0: float = 1.0,
        a0: float = 2.0,
        alpha0: float = 0.1,
        lam: float = 0.0,
        exception_alpha0: float = 0.02,
        exception_lam: float = 0.0,
        K: int = 5,
        epochs: int = 500,
        lr: float = 0.05,
        patience: int = 40,
        laplace: bool = True,
        seed: int = 0,
    ):
        self.features = list(features)
        self.target = [target] if isinstance(target, str) else list(target)
        self.discovery = discovery or UniverseDiscoveryConfig()
        self.mode = mode
        self.kappa0 = kappa0
        self.a0 = a0
        self.alpha0 = alpha0
        self.lam = lam
        self.exception_alpha0 = exception_alpha0
        self.exception_lam = exception_lam
        self.K = K
        self.epochs = epochs
        self.lr = lr
        self.patience = patience
        self.laplace = laplace
        self.seed = seed

    # ------------------------------------------------------------------ #
    def _prep(self, df):
        return self.encoder_.transform(df)

    def fit(self, df: pd.DataFrame, val_df: Optional[pd.DataFrame] = None):
        raw_train = df.reset_index(drop=True).copy()
        raw_val = None if val_df is None else val_df.reset_index(drop=True).copy()
        self.encoder_ = CategoryEncoder().fit(raw_train, self.features)
        train = self.encoder_.transform(raw_train)
        val = None if raw_val is None else self.encoder_.transform(raw_val)
        target_col = self.target[0]
        cfg = self.discovery

        # 1) Fit low-order base SMM.  This remains a first-class comparator.
        self.base_model_ = SMM(
            self.features, self.target,
            mode=self.mode, kappa0=self.kappa0, a0=self.a0,
            alpha0=self.alpha0, lam=self.lam, cross_fit=True, K=self.K,
            max_order=cfg.base_order, epochs=self.epochs, lr=self.lr,
            patience=self.patience, laplace=self.laplace, seed=self.seed,
        ).fit(raw_train, raw_val)

        base_cf = self.base_model_._cf
        residuals = train[target_col].to_numpy(float) - _mixture_mean_from_cf(base_cf, self.base_model_.weight_vector_)

        # 2) Sparse support lattice and candidate discovery.
        cube = SparseCube(train, self.features, self.target)
        self.cube_ = cube
        candidates = generate_candidate_cells(train, self.features, self.target, residuals, cube, cfg)
        scored = score_candidates(
            train, self.features, self.target, candidates, cube, self.base_model_.predictor_.subset_maker.prior,
            cfg, K=self.K, seed=self.seed,
        )
        promoted, exceptions = select_universe(scored, self.features, cfg, len(train))
        self.candidates_ = scored
        self.promoted_subsets_ = promoted
        self.selected_exceptions_ = exceptions

        # 3) Build final component specs: low-order base + promoted subsets + exceptions.
        base_subsets = _powerset(self.features, 1, cfg.base_order)
        components: List[ComponentSpec] = [
            ComponentSpec(kind="subset", subset=s, source="base") for s in base_subsets
        ]
        promoted_set = set(promoted)
        for s in promoted:
            if s not in set(base_subsets):
                components.append(ComponentSpec(kind="subset", subset=s, source="promoted"))
        for c in exceptions:
            components.append(
                ComponentSpec(
                    kind="exception", subset=c.subset, cell=c.cell, source="exception",
                    parent_subset=c.parent_subset, parent_cell=c.parent_cell,
                    support=c.support, gain=c.gain, utility=c.utility,
                    effect_prob=c.effect_prob,
                )
            )
        self.components_ = components

        # 4) Fit the provisional discovered universe, then recognize and prune
        # unused cells (negligible realized weight) and optionally run the
        # validation-gated backward deletion of paper Algorithm 1.
        self.provisional_components_ = list(components)
        prov = self._fit_universe(components, train, val, target_col)
        self._prov_val_nll_ = prov["val_nll"]
        kept, final, records = self._prune_universe(prov, train, val, target_col)

        self.components_ = kept
        self.pruning_records_ = records
        self.pruned_components_ = [r["component"] for r in records]
        self._final_val_nll_ = final["val_nll"]

        self.model_ = final["model"]
        self.weight_vector_ = final["weights"]
        self.predictor_ = final["predictor"]
        self.subsets_ = final["subsets"]
        self.alpha_ = final["alpha"]
        self._cf = final["cf"]
        self.sigma_pi_ = (
            compute_posterior_covariance(final["model"].eta, final["cf"], final["alpha"])
            if self.laplace else None
        )
        self.used_base_model_ = False

        # 5) Optional validation gate.  If the pruned discovered model does not
        # improve validation NLL over the low-order base, delegate predictions to
        # the base SMM while keeping the discovery artifacts for analysis.
        self.validation_scores_ = {}
        if val is not None and cfg.validation_gate:
            yv = raw_val[target_col].to_numpy(float)
            base_nll = self.base_model_.nll(raw_val, yv)
            disc_nll = self.predictor_.nll(val, yv)
            self.validation_scores_ = {"base_nll": base_nll, "discovered_nll": disc_nll}
            if disc_nll > base_nll - cfg.min_val_improvement:
                self.used_base_model_ = True
        return self

    # ------------------------------------------------------------------ #
    def _fit_universe(self, components, train, val, target_col):
        """Cross-fit + MAP-fit an SMM over ``components`` (no Laplace); returns a
        result dict reused by the initial fit and by every pruning trial."""
        components = list(components)
        cf = crossfit_universe_components(
            train, self.features, self.target, components,
            K=self.K, seed=self.seed, mode=self.mode, kappa0=self.kappa0, a0=self.a0,
        )
        alpha = _component_alpha_vector(
            components, self.alpha0, self.lam, self.exception_alpha0, self.exception_lam
        )
        val_comp = None
        if val is not None:
            vc = cf["full_maker"].batch_components(torch.tensor(val[self.features].to_numpy()))
            val_comp = (vc, torch.tensor(val[target_col].to_numpy(dtype=np.float32)))
        model = _fit_weight_model(
            cf, alpha, self.epochs, self.lr, self.patience, self.seed, val_comp=val_comp
        )
        weights = torch.softmax(model.eta.detach(), dim=0)
        predictor = SubsetMixturePredictor(cf["full_maker"], weights)
        val_nll = None
        if val is not None:
            val_nll = float(predictor.nll(val, val[target_col].to_numpy(float)))
        return dict(components=components, cf=cf, alpha=alpha, model=model,
                    weights=weights, predictor=predictor, subsets=cf["subsets"], val_nll=val_nll)

    def _prune_universe(self, prov, train, val, target_col):
        """Recognize and prune unused components (cells) from the provisional
        universe.  Low-order base subsets are always protected.

        Two stages, both leaving the low-order backbone intact:
          1. drop components the MAP leaves unused (realized weight below
             ``prune_weight_floor``), refit once;
          2. optional validation-gated greedy backward deletion.

        Returns ``(kept_components, final_result, records)``.
        """
        cfg = self.discovery
        kept = list(prov["components"])
        cur = prov
        records = []

        def is_protected(spec):
            return spec.kind == "subset" and spec.source == "base"

        def diag(res):
            """Global simplex weight, realized (mean active) weight, active rate."""
            w = res["weights"].detach().cpu().numpy()
            c = res["predictor"]._components(train)
            return w, c["tilde"].mean(axis=0), c["mask"].mean(axis=0)

        # Stage 1: prune components the mixture leaves unused.  "Unused" is a near
        # zero *global* weight theta_m (contributes ~0 to every prediction), not a
        # small realized weight -- a rare exception is active on few rows, so its
        # realized weight is small even when it matters where it fires.
        if cfg.prune_unused and any(not is_protected(s) for s in kept):
            W, R, A = diag(cur)
            unused_idx = [j for j, spec in enumerate(kept)
                          if not is_protected(spec) and W[j] < cfg.prune_weight_floor]
            new_kept = [spec for j, spec in enumerate(kept) if j not in set(unused_idx)]
            if unused_idx and new_kept:
                trial = self._fit_universe(new_kept, train, val, target_col)
                accept = (val is None or cur["val_nll"] is None
                          or trial["val_nll"] <= cur["val_nll"] + cfg.backward_drop_tol)
                if accept:
                    for j in unused_idx:
                        records.append(dict(component=kept[j], reason="unused_low_weight",
                                            global_weight=float(W[j]), realized_weight=float(R[j]),
                                            active_rate=float(A[j]),
                                            val_before=cur["val_nll"], val_after=trial["val_nll"]))
                    kept, cur = new_kept, trial

        # Stage 2: validation-gated backward deletion via a NO-REFIT deletion-loss
        # proxy.  Under the fitted weights, deleting component j gives, per row,
        # N_{i,-j}=N_i - theta_j A_ij p_ij and Z_{i,-j}=Z_i - theta_j A_ij, so the
        # val NLL change is computed for ALL components in one vectorized pass; we
        # then drop the safe ones and refit ONCE (was one full refit per candidate).
        if cfg.backward_prune and val is not None and cur["val_nll"] is not None:
            w = cur["weights"].detach().cpu().numpy()
            c = cur["predictor"]._components(val)
            yv = val[target_col].to_numpy(float)
            p = np.exp(_cells.student_t_logpdf_np(yv[:, None], c["loc"], c["scale2"], c["df"]))
            wA = w[None, :] * c["mask"].astype(float)               # theta_m A_im
            N = (wA * p).sum(axis=1); Z = wA.sum(axis=1)
            valid = Z > 1e-300
            if valid.any():
                Nm = N[:, None] - wA * p                            # N_{i,-j}
                Zm = Z[:, None] - wA                                # Z_{i,-j}
                okm = (Zm > 1e-300) & (Nm > 1e-300)
                logp = np.log(N[valid]) - np.log(Z[valid])          # [n_valid]
                logpm = np.where(okm, np.log(np.where(okm, Nm, 1.0))
                                 - np.log(np.where(okm, Zm, 1.0)), np.nan)
                delta = logp[:, None] - logpm[valid]                # deletion loss per row/comp
                sole = (c["mask"][valid].astype(bool) & ~okm[valid]).any(axis=0)  # j sole-active somewhere
                with np.errstate(invalid="ignore"):
                    loss = np.where(sole, np.inf, np.nanmean(delta, axis=0))
                drop = {j for j, spec in enumerate(kept)
                        if not is_protected(spec) and loss[j] <= cfg.backward_drop_tol}
                survivors = [spec for j, spec in enumerate(kept) if j not in drop]
                if drop and survivors:
                    refit = self._fit_universe(survivors, train, val, target_col)
                    for j in sorted(drop):
                        records.append(dict(component=kept[j], reason="backward_deleted",
                                            deletion_loss=float(loss[j]),
                                            val_before=cur["val_nll"], val_after=refit["val_nll"]))
                    kept, cur = survivors, refit
        return kept, cur, records

    # ------------------------------------------------------------------ #
    @property
    def active_predictor_(self):
        return self.base_model_.predictor_ if self.used_base_model_ else self.predictor_

    def _active_prep(self, df):
        return self.base_model_._prep(df) if self.used_base_model_ else self._prep(df)

    def predict(self, df):
        if self.used_base_model_:
            return self.base_model_.predict(df)
        return self.predictor_.predict(self._prep(df))

    def predict_with_uncertainty(self, df, return_components: bool = False):
        if self.used_base_model_:
            return self.base_model_.predict_with_uncertainty(df, return_components=return_components)
        return predict_with_uncertainty(self.predictor_, self.sigma_pi_, self._prep(df), return_components=return_components)

    def nll(self, df, y):
        if self.used_base_model_:
            return self.base_model_.nll(df, y)
        return self.predictor_.nll(self._prep(df), y)

    def crps(self, df, y, grid_size=512, span=10.0):
        if self.used_base_model_:
            return self.base_model_.crps(df, y, grid_size=grid_size, span=span)
        return self.predictor_.crps(self._prep(df), y, grid_size=grid_size, span=span)

    def interval(self, df, level=0.95, include_weight_uncertainty=False):
        if self.used_base_model_:
            return self.base_model_.interval(df, level=level, include_weight_uncertainty=include_weight_uncertainty)
        return self.predictor_.interval(
            self._prep(df), level=level, sigma_pi=self.sigma_pi_,
            include_weight_uncertainty=include_weight_uncertainty,
        )

    # ------------------------------------------------------------------ #
    # Diagnostics and reports
    def candidate_table(self, top_k: Optional[int] = 50):
        rows = []
        for c in self.candidates_[: top_k if top_k is not None else len(self.candidates_)]:
            rows.append(dict(
                subset=c.subset, order=c.order, cell=c.cell, support=c.support,
                parent_subset=c.parent_subset, parent_cell=c.parent_cell,
                parent_support=c.parent_support, gain=c.gain, utility=c.utility,
                effect_prob=c.effect_prob, n_scored=c.n_scored,
            ))
        return pd.DataFrame(rows)

    def exception_table(self, decode: bool = True):
        rows = []
        for c in self.selected_exceptions_:
            cell = self.encoder_.label(c.subset, c.cell) if decode else c.cell
            parent_cell = None
            if c.parent_subset is not None and c.parent_cell is not None:
                parent_cell = self.encoder_.label(c.parent_subset, c.parent_cell) if decode else c.parent_cell
            rows.append(dict(
                subset=c.subset, order=c.order, cell=cell, support=c.support,
                parent_subset=c.parent_subset, parent_cell=parent_cell,
                parent_support=c.parent_support, gain=c.gain, utility=c.utility,
                effect_prob=c.effect_prob, n_scored=c.n_scored,
            ))
        return pd.DataFrame(rows).sort_values("utility", ascending=False).reset_index(drop=True) if rows else pd.DataFrame()

    def component_table(self):
        pi = self.weight_vector_.detach().cpu().numpy()
        rows = []
        for j, spec in enumerate(self.components_):
            rows.append(dict(
                component_index=j,
                component=spec.label,
                kind=spec.kind,
                source=spec.source,
                subset=spec.subset,
                order=spec.order,
                cell=spec.cell,
                parent_subset=spec.parent_subset,
                parent_cell=spec.parent_cell,
                support=spec.support,
                gain=spec.gain,
                utility=spec.utility,
                effect_prob=spec.effect_prob,
                weight=float(pi[j]),
            ))
        df = pd.DataFrame(rows).sort_values("weight", ascending=False).reset_index(drop=True)
        df["cumulative_weight"] = df["weight"].cumsum()
        return df

    def active_weight_table(self, df: Optional[pd.DataFrame] = None):
        """Global weight plus empirical active rate and realized mean weight."""
        if df is None:
            c = self.predictor_._components(self._cf["full_maker"].df)
        else:
            c = self.predictor_._components(self._prep(df))
        pi = self.weight_vector_.detach().cpu().numpy()
        rows = []
        for j, spec in enumerate(self.components_):
            rows.append(dict(
                component_index=j, component=spec.label, kind=spec.kind, source=spec.source,
                subset=spec.subset, order=spec.order, global_weight=float(pi[j]),
                active_rate=float(c["mask"][:, j].mean()),
                realized_mean_weight=float(c["tilde"][:, j].mean()),
            ))
        return pd.DataFrame(rows).sort_values("realized_mean_weight", ascending=False).reset_index(drop=True)

    def discovery_report(self):
        cfg = self.discovery
        return dict(
            base_order=cfg.base_order,
            max_order=cfg.max_order,
            min_support=cfg.min_support,
            n_candidates=len(self.candidates_),
            n_positive_candidates=int(sum(c.utility > 0 for c in self.candidates_)),
            n_promoted_subsets=len(self.promoted_subsets_),
            n_exceptions=len(self.selected_exceptions_),
            n_provisional_components=len(getattr(self, "provisional_components_", self.components_)),
            n_pruned_components=len(getattr(self, "pruned_components_", [])),
            n_components=len(self.components_),
            used_base_model=self.used_base_model_,
            validation_scores=self.validation_scores_,
        )

    def pruning_report(self):
        """Summary of unused-cell recognition and validation-gated deletion."""
        recs = getattr(self, "pruning_records_", [])
        by_reason: Dict[str, int] = {}
        for r in recs:
            by_reason[r["reason"]] = by_reason.get(r["reason"], 0) + 1
        pruned = getattr(self, "pruned_components_", [])
        return dict(
            n_provisional=len(getattr(self, "provisional_components_", [])),
            n_final=len(self.components_),
            n_pruned=len(pruned),
            n_pruned_exceptions=int(sum(c.kind == "exception" for c in pruned)),
            n_pruned_subsets=int(sum(c.kind == "subset" for c in pruned)),
            pruned_by_reason=by_reason,
            val_nll_provisional=getattr(self, "_prov_val_nll_", None),
            val_nll_final=getattr(self, "_final_val_nll_", None),
            prune_unused=self.discovery.prune_unused,
            prune_weight_floor=self.discovery.prune_weight_floor,
            backward_prune=self.discovery.backward_prune,
        )

    def cell_table(self, status: str = "active", decode: bool = True):
        """Exception cells by lifecycle status.

        ``status="active"`` -- exception cells retained in the final universe
        (with global and realized weight); ``"pruned"`` -- exception cells removed
        as unused or by backward deletion (with the prune reason); ``"all"`` --
        every exception cell in the provisional universe.
        """
        if status not in ("active", "pruned", "all"):
            raise ValueError("status must be 'active', 'pruned', or 'all'")
        pi = self.weight_vector_.detach().cpu().numpy()
        weight_of = {id(spec): float(pi[j]) for j, spec in enumerate(self.components_)}
        try:
            c = self.predictor_._components(self._cf["full_maker"].df)
            Rw = c["tilde"].mean(axis=0); Ac = c["mask"].mean(axis=0)
            realized_of = {id(self.components_[j]): (float(Rw[j]), float(Ac[j]))
                           for j in range(len(self.components_))}
        except Exception:
            realized_of = {}
        reason_of = {id(r["component"]): r["reason"] for r in getattr(self, "pruning_records_", [])}
        if status == "active":
            specs = [s for s in self.components_ if s.kind == "exception"]
        elif status == "pruned":
            specs = [s for s in getattr(self, "pruned_components_", []) if s.kind == "exception"]
        else:
            specs = [s for s in getattr(self, "provisional_components_", []) if s.kind == "exception"]
        rows = []
        for spec in specs:
            cell = self.encoder_.label(spec.subset, spec.cell) if (decode and spec.cell is not None) else spec.cell
            rw, ar = realized_of.get(id(spec), (np.nan, np.nan))
            rows.append(dict(
                subset=spec.subset, order=spec.order, cell=cell, support=spec.support,
                gain=spec.gain, utility=spec.utility, effect_prob=spec.effect_prob,
                status=("active" if id(spec) in weight_of else "pruned"),
                prune_reason=reason_of.get(id(spec)),
                global_weight=weight_of.get(id(spec), np.nan),
                realized_weight=rw, active_rate=ar,
            ))
        if not rows:
            return pd.DataFrame()
        df = pd.DataFrame(rows)
        sort_col = "global_weight" if status == "active" else "support"
        return df.sort_values(sort_col, ascending=False).reset_index(drop=True)

    def weight_table(self, top_k=None):
        df = self.component_table()
        return df.head(top_k) if top_k else df

    def diagnostics(self):
        pi = self.weight_vector_.detach().cpu().numpy()
        orders = np.array([c.order for c in self.components_])
        p = np.clip(pi, 1e-12, None)
        H = float(-(p * np.log(p)).sum())
        return dict(
            H=H,
            N_eff=float(np.exp(H)),
            HHI=float((pi ** 2).sum()),
            max_H=float(np.log(len(pi))),
            order_mass={int(k): float(pi[orders == k].sum()) for k in np.unique(orders)},
            n_components=len(pi),
            n_exceptions=len(self.selected_exceptions_),
            n_promoted_subsets=len(self.promoted_subsets_),
            used_base_model=self.used_base_model_,
        )

    def explain(self, row_df, centered=True, by_order=False):
        if self.used_base_model_:
            return self.base_model_.explain(row_df, centered=centered, by_order=by_order)
        r = self._prep(row_df)
        if by_order:
            return self.predictor_.explain_order(r, centered=centered)
        e = self.predictor_.explain(r, centered=centered)
        # Add component kind/source and decode cells for readability.
        kinds = []
        sources = []
        decoded = []
        for _, row in e.iterrows():
            # Match by subset and row cell among active components; fall back to subset label.
            match_idx = None
            for j, spec in enumerate(self.components_):
                if spec.subset == tuple(row["subset"]):
                    if spec.kind == "exception" and tuple(row["cell"]) != spec.cell:
                        continue
                    match_idx = j; break
            spec = self.components_[match_idx] if match_idx is not None else None
            kinds.append(spec.kind if spec else "subset")
            sources.append(spec.source if spec else "unknown")
            decoded.append(self.encoder_.label(tuple(row["subset"]), tuple(row["cell"])))
        e["kind"] = kinds
        e["source"] = sources
        e["cell"] = decoded
        return e


# --------------------------------------------------------------------------- #
# Evaluation helper
# --------------------------------------------------------------------------- #
def compare_universe_discovery(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    features,
    target,
    val_df: Optional[pd.DataFrame] = None,
    configs: Optional[Dict[str, UniverseDiscoveryConfig]] = None,
    include_base: bool = True,
    base_order: int = 2,
    **kwargs,
):
    """Fit several discovery settings and return a tidy comparison table.

    Extra keyword arguments are passed to ``UniverseDiscoverySMM``.  A compatible
    subset is passed to the ordinary ``SMM`` baseline so discovery-only knobs such
    as ``exception_alpha0`` do not break the baseline fit.
    """
    target_col = target[0] if isinstance(target, (list, tuple)) else str(target)
    y_test = test_df[target_col].to_numpy(float)
    rows = []
    fitted = {}
    smm_allowed = {
        "mode", "kappa0", "a0", "alpha0", "lam", "subset_prior",
        "cross_fit", "K", "epochs", "lr", "patience", "laplace", "seed",
    }
    smm_kwargs = {k: v for k, v in kwargs.items() if k in smm_allowed}
    if include_base:
        base = SMM(features, target, max_order=base_order, **smm_kwargs).fit(train_df, val_df)
        mean = base.predict(test_df)
        lo, hi = base.interval(test_df, level=0.95)
        rows.append(dict(
            model=f"base_k{base_order}", RMSE=float(np.sqrt(np.mean((mean - y_test) ** 2))),
            NLL=base.nll(test_df, y_test), CRPS=base.crps(test_df, y_test),
            Cov95=float(((y_test >= lo) & (y_test <= hi)).mean()),
            Width=float(np.mean(hi - lo)), n_components=len(base.subsets_),
            n_exceptions=0, n_promoted_subsets=0, used_base_model=False,
        ))
        fitted[f"base_k{base_order}"] = base
    configs = configs or {"universe_discovery": UniverseDiscoveryConfig(base_order=base_order)}
    for name, cfg in configs.items():
        m = UniverseDiscoverySMM(features, target, discovery=cfg, **kwargs).fit(train_df, val_df)
        mean = m.predict(test_df)
        lo, hi = m.interval(test_df, level=0.95)
        rows.append(dict(
            model=name,
            RMSE=float(np.sqrt(np.mean((mean - y_test) ** 2))),
            NLL=m.nll(test_df, y_test), CRPS=m.crps(test_df, y_test),
            Cov95=float(((y_test >= lo) & (y_test <= hi)).mean()),
            Width=float(np.mean(hi - lo)),
            n_components=len(m.components_),
            n_exceptions=len(m.selected_exceptions_),
            n_promoted_subsets=len(m.promoted_subsets_),
            used_base_model=m.used_base_model_,
        ))
        fitted[name] = m
    return pd.DataFrame(rows), fitted
