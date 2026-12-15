"""
HRSMM: Hierarchical (optionally reliability-gated) Subset Mixture Model.

An extension of SMM with two independently-ablatable changes:
  (1) hierarchical parent-centered cell shrinkage  -- the performance advance;
  (2) row-specific reliability-adjusted weights    -- an optional gate.

Recommended default: hierarchy ON, gate OFF (the default). A multi-seed ablation
(paper/legacy/smm_performance_extensions.tex, Sec. "Empirical evaluation") shows the
hierarchical cells drive the gains -- beating gradient boosting on NLL across all
six benchmarks -- while the reliability gate adds no meaningful gain there, so it
is disabled by default:

    from smm import HRSMM, HierarchicalCellConfig
    m = HRSMM(features, target, hierarchy=HierarchicalCellConfig(order_gamma=0.5)).fit(train, val)
    m.hierarchy_report()          # per-cell shrinkage toward parents
    # experimental: HRSMM(..., gate=ReliabilityGateConfig(enabled=True))

The default `SMM` is untouched. HRSMM reuses all of SMM's training, exact-mixture
inference, uncertainty, and diagnostics by swapping only the component maker
(`HierarchicalSubsetMaker`), so with the gate disabled its weights are the ordinary
global SMM weights and only the cell means/variances change.
"""

import json

import numpy as np
import torch

from .smm import SMM
from .crossfit import crossfit_components, fallback_tuple
from .hierarchy import HierarchicalSubsetMaker, HierarchicalCellConfig
from .encoding import CategoryEncoder
from .model import order_aware_alpha
from .gating import (
    ReliabilityGateConfig, make_reliability_features, ReliabilityGatedWeightsModel,
    gated_subset_mixture_neg_log_posterior, ReliabilityGatedPredictor,
)


class HRSMM(SMM):
    def __init__(self, features, target, hierarchy=None, gate=None, **smm_kwargs):
        super().__init__(features, target, **smm_kwargs)
        # kappa0 / a0 are set either at the top level or in `hierarchy`; the hierarchical
        # cells read the config, so a top-level value is carried into it, and two
        # different values are an error rather than one being silently ignored.
        top = {k: smm_kwargs[k] for k in ("kappa0", "a0") if k in smm_kwargs}
        if hierarchy is None:
            hierarchy = HierarchicalCellConfig(**{k: float(v) for k, v in top.items()})
        else:
            for k, v in top.items():
                if float(v) != float(getattr(hierarchy, k)):
                    raise ValueError(f"{k}={v} conflicts with hierarchy.{k}="
                                     f"{getattr(hierarchy, k)}; set it in one place.")
        self.hierarchy = hierarchy
        self.gate = gate if gate is not None else ReliabilityGateConfig(enabled=False)

    def _train_components(self, df):
        sf = self.subset_prior.as_filter() if self.subset_prior is not None else None
        if not self.hierarchy.enabled:
            return super()._train_components(df)                 # ordinary SMM cells
        mk = {"hierarchy": self.hierarchy}
        if self.cross_fit:
            return crossfit_components(
                df, self.features, self.target, K=self.K, seed=self.seed,
                mode=self.mode, kappa0=self.kappa0, a0=self.a0, max_order=self.max_order,
                subset_filter=sf, maker_class=HierarchicalSubsetMaker, maker_kwargs=mk)
        maker = HierarchicalSubsetMaker(
            df, self.features, self.target, mode=self.mode, kappa0=self.kappa0, a0=self.a0,
            max_order=self.max_order, subset_filter=sf, hierarchy=self.hierarchy)
        X = torch.tensor(df[self.features].to_numpy())
        c = maker.batch_components(X)
        return dict(loc=c["loc"], scale2=c["scale2"], df=c["df"], mask=c["mask"],
                    y=torch.tensor(df[self.target[0]].to_numpy(dtype=np.float32)),
                    subsets=maker.subsets, full_maker=maker, fallback=fallback_tuple(maker))

    # --- fit: dispatch to the gated path when the reliability gate is on --- #
    def fit(self, df, val_df=None):
        if getattr(self.gate, "enabled", False):
            return self._fit_gated(df, val_df)
        return super().fit(df, val_df)

    def _fit_gated(self, df, val_df=None):
        if not self.cross_fit:
            raise ValueError("Reliability gating requires cross_fit=True "
                             "(out-of-fold support/Var(mu) features for the gate).")
        torch.manual_seed(self.seed)
        self.encoder_ = CategoryEncoder().fit(df, self.features)
        dfe = self.encoder_.transform(df)
        vale = self.encoder_.transform(val_df) if val_df is not None else None

        cf = self._train_components(dfe)
        self.subsets_ = cf["subsets"]
        self.alpha_ = (self.subset_prior.alpha_vector(self.subsets_)
                       if self.subset_prior is not None
                       else order_aware_alpha(self.subsets_, self.alpha0, self.lam))
        orders, gvar = cf["orders"], cf["global_var"]
        feats_tr = make_reliability_features(cf["n"], cf["var_mu"], orders, gvar, self.gate,
                                             disagreement=cf.get("disagreement"))

        model = ReliabilityGatedWeightsModel(len(self.subsets_), self.gate)
        opt = torch.optim.Adam(model.parameters(), lr=self.lr)

        val_pack = None
        if vale is not None:
            vc = cf["full_maker"].batch_components(torch.tensor(vale[self.features].to_numpy()))
            vfeats = make_reliability_features(vc["n"], vc["var_mu"], orders, gvar, self.gate,
                                               disagreement=vc.get("disagreement"))
            yv = torch.tensor(vale[self.target[0]].to_numpy(dtype=np.float32))
            val_pack = (vc, vfeats, yv)

        def loss_fn():
            return gated_subset_mixture_neg_log_posterior(
                model(feats_tr), model.eta, cf["y"], cf["loc"], cf["scale2"], cf["df"],
                mask=cf["mask"], alpha=self.alpha_, fallback=cf["fallback"],
                beta=model.betas(), beta_l2=self.gate.beta_l2, reduction="mean")

        best, bad = (float("inf"), None), 0
        for _ in range(self.epochs):
            opt.zero_grad(); loss = loss_fn(); loss.backward(); opt.step()
            monitor = self._gated_val_nll(model, val_pack) if val_pack else float(loss.item())
            if monitor < best[0] - 1e-6:
                best, bad = (monitor, {k: v.clone() for k, v in model.state_dict().items()}), 0
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best[1] is not None:
            model.load_state_dict(best[1])

        self.model_ = model
        self.weight_vector_ = torch.softmax(model.eta.detach(), dim=0)
        self.predictor_ = ReliabilityGatedPredictor(cf["full_maker"], model, self.gate, gvar, orders)
        self.sigma_pi_ = None                         # Laplace over (eta, beta) not implemented
        self.sigma_eta_ = self.eta_laplace_ = None
        self._cf = cf
        return self

    @staticmethod
    def _gated_val_nll(model, val_pack):
        vc, vfeats, yv = val_pack
        with torch.no_grad():
            return float(gated_subset_mixture_neg_log_posterior(
                model(vfeats), model.eta, yv, vc["loc"], vc["scale2"], vc["df"],
                mask=vc["mask"], alpha=1.0, reduction="mean").item())

    # --- Phase-1 diagnostics ------------------------------------------- #
    def base_weight_table(self, top_k=None):
        """Global base weights (same role as SMM.weight_table)."""
        return self.weight_table(top_k=top_k)

    def realized_weight_table(self, df):
        """Mean realized (row-normalized) weight and active rate per subset over `df`."""
        import pandas as pd
        c = self.predictor_._components(self._prep(df))
        pi = self.weight_vector_.numpy()
        return (pd.DataFrame({"subset": self.subsets_, "order": [len(s) for s in self.subsets_],
                              "base_weight": pi, "realized_weight": c["tilde"].mean(axis=0),
                              "active_rate": c["mask"].mean(axis=0)})
                .sort_values("realized_weight", ascending=False).reset_index(drop=True))

    def gate_coefficients(self):
        """Learned reliability-gate coefficients (signed). None while the gate is off."""
        import pandas as pd
        m = getattr(self, "model_", None)
        if not isinstance(m, ReliabilityGatedWeightsModel):
            return None
        interp = {"log_n": "more support -> higher local weight",
                  "var_mu": "more cell uncertainty -> lower local weight",
                  "order": "higher interaction order -> lower local weight"}
        return pd.DataFrame({
            "coefficient": ["beta_" + nm for nm in m.feature_names],
            "value": m.betas().detach().numpy(),
            "interpretation": [interp.get(nm, "") for nm in m.feature_names],
        })

    def hierarchy_report(self, subset=None, top_k=30, sort_by="shrinkage"):
        """Per-cell shrinkage toward parents: raw cell mean, parent-mixture mean,
        posterior mean, and shrinkage fraction |post-raw| / |parent-raw| in [0,1]
        (0 = stays at the raw cell mean, 1 = fully shrunk to the parent)."""
        import pandas as pd
        info = getattr(self.predictor_.subset_maker, "hier_info", None)
        if info is None:
            raise RuntimeError("hierarchy_report requires hierarchy.enabled=True")
        subsets = [tuple(subset)] if subset is not None else list(info.keys())
        rows = []
        for s in subsets:
            for cell, (raw, parent, post, n) in info.get(s, {}).items():
                denom = abs(parent - raw)
                rows.append(dict(subset=s, order=len(s), cell=self.encoder_.label(s, cell), n=n,
                                 raw_mean=raw, parent_mean=parent, posterior_mean=post,
                                 shrinkage_to_parent=float(abs(post - raw) / denom) if denom > 1e-12 else 0.0))
        df = pd.DataFrame(rows)
        if not len(df):
            return df
        key = {"shrinkage": "shrinkage_to_parent"}.get(sort_by, sort_by)
        return df.sort_values(key, ascending=(sort_by == "n")).head(top_k).reset_index(drop=True)


# ---------------------------------------------------------------------- #
#  Ablation / selection harness
# ---------------------------------------------------------------------- #
# spec = (hierarchy_enabled, gate_enabled, use_parent_disagreement); None = base SMM.
_HRSMM_VARIANTS = {
    "smm":            None,
    "hierarchy_only": (True,  False, False),
    "gate_only":      (False, True,  False),
    "full":           (True,  True,  False),   # gate v1 (no parent-disagreement feature)
    "full_gatev2":    (True,  True,  True),     # gate v2 (adds parent-disagreement)
}


def _score_model(m, test_df, y, level=0.95):
    y = np.asarray(y, float)
    mean = np.asarray(m.predict(test_df), float)
    lo, hi = m.interval(test_df, level=level)
    a = 1.0 - level
    return dict(
        RMSE=float(np.sqrt(np.mean((mean - y) ** 2))),
        NLL=float(m.nll(test_df, y)), CRPS=float(m.crps(test_df, y)),
        Cov95=float(np.mean((y >= lo) & (y <= hi))),
        IS95=float(np.mean((hi - lo) + (2 / a) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)))),
        Width=float(np.mean(hi - lo)))


def compare_hrsmm_variants(train_df, test_df, features, target, val_df=None,
                           variants=None, gammas=(0.0, 0.5, 1.0), seed=0, **smm_kwargs):
    """Fit and score the HRSMM ablation ladder over the same data; returns a tidy,
    manifest-ready table (one row per variant).

    Variants: ``smm``, ``hierarchy_only``, ``gate_only``, ``full`` (gate v1),
    ``full_gatev2`` (gate v2 with the parent-disagreement feature). For variants
    with hierarchy, the order-growth ``gamma`` is selected by validation NLL when
    ``val_df`` is given. Columns include RMSE/NLL/CRPS/Cov95/IS95/Width plus
    ``N_eff``, ``order_mass``, and ``gate_coefficients`` (JSON) for auditability.
    """
    import pandas as pd
    tgt = target[0] if isinstance(target, (list, tuple)) else target
    y = test_df[tgt].to_numpy(float)
    yva = val_df[tgt].to_numpy(float) if val_df is not None else None
    variants = variants or list(_HRSMM_VARIANTS)
    rows = []
    for v in variants:
        spec = _HRSMM_VARIANTS[v]
        gamma = np.nan
        if spec is None:
            m = SMM(features, target, seed=seed, **smm_kwargs).fit(train_df, val_df)
        else:
            hier_on, gate_on, disagree = spec
            gate = ReliabilityGateConfig(enabled=gate_on, use_parent_disagreement=disagree)
            if hier_on and val_df is not None:
                best, best_v = None, np.inf
                for g in gammas:
                    mm = HRSMM(features, target, seed=seed,
                               hierarchy=HierarchicalCellConfig(order_gamma=g), gate=gate,
                               **smm_kwargs).fit(train_df, val_df)
                    vv = mm.nll(val_df, yva)
                    if vv < best_v:
                        best_v, best, gamma = vv, mm, g
                m = best
            else:
                gamma = 0.0 if hier_on else np.nan
                m = HRSMM(features, target, seed=seed,
                          hierarchy=HierarchicalCellConfig(enabled=hier_on,
                                                           order_gamma=(gamma if hier_on else 0.0)),
                          gate=gate, **smm_kwargs).fit(train_df, val_df)
        s = _score_model(m, test_df, y)
        diag = m.diagnostics()
        gc = m.gate_coefficients() if hasattr(m, "gate_coefficients") else None
        rows.append(dict(
            method=v, max_order=smm_kwargs.get("max_order"), order_gamma=gamma,
            hierarchy_enabled=bool(spec and spec[0]), gate_enabled=bool(spec and spec[1]),
            gate_v2=bool(spec and spec[2]), **s, N_eff=float(diag["N_eff"]),
            order_mass=json.dumps({int(k): round(float(x), 4) for k, x in diag["order_mass"].items()}),
            gate_coefficients=(json.dumps({r.coefficient: round(float(r.value), 4)
                                           for r in gc.itertuples()}) if gc is not None else ""),
        ))
    return pd.DataFrame(rows)
