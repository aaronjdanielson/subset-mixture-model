"""
Row-specific reliability-adjusted mixture weights for SMM (experimental, HRSMM).

The default SMM uses a single global weight per subset. Reliability gating makes
the weight of subset s at row x depend on the reliability of the cell s selects
there -- its support n and posterior mean-uncertainty Var(mu|D) -- via

    ell_s(x) = eta_s + beta_n log(n+1) - beta_v log(1 + Var(mu|D)/sigma_y^2) - beta_k |s|,
    pi~_s(x) = softmax over valid subsets of ell_s(x),

so well-supported cells are up-weighted and uncertain / high-order cells are
down-weighted locally, while eta and the Dirichlet prior keep a global
interpretable base weight. The base SMM is untouched; this is used by HRSMM when
`gate.enabled=True`.
"""

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .cells import student_t_logpdf
from .predictor import SubsetMixturePredictor


@dataclass
class ReliabilityGateConfig:
    """
    Hyperparameters for reliability-gated local weights.

    enabled:         master switch. When False, HRSMM uses global weights.
    use_log_n:       include the log-support feature log(n+1).
    use_var_mu:      include the scaled mean-uncertainty feature log(1+Var(mu|D)/sigma_y^2).
    use_order:       include the interaction-order feature |s|.
    constrain_signs: force support to raise and uncertainty/order to lower the
                     local logit (softplus-positive magnitudes with fixed signs).
    beta_l2:         ridge penalty on the gate coefficients.
    beta_init_*:     initial raw coefficient values.
    """

    enabled: bool = False
    use_log_n: bool = True
    use_var_mu: bool = True
    use_order: bool = True
    use_parent_disagreement: bool = True
    constrain_signs: bool = True
    beta_l2: float = 1e-3
    beta_init_log_n: float = 0.0
    beta_init_var_mu: float = 0.0
    beta_init_order: float = 0.0
    beta_init_parent_disagreement: float = 0.0


# --------------------------------------------------------------------------- #
# Reliability features
# --------------------------------------------------------------------------- #
def _feature_specs(config):
    """(name, sign, init_magnitude) per enabled feature; sign fixes the constrained
    direction, init_magnitude is the initial |beta| (not the raw pre-softplus value)."""
    specs = []
    if config.use_log_n:
        specs.append(("log_n", +1.0, config.beta_init_log_n))
    if config.use_var_mu:
        specs.append(("var_mu", -1.0, config.beta_init_var_mu))
    if config.use_order:
        specs.append(("order", -1.0, config.beta_init_order))
    if config.use_parent_disagreement:
        specs.append(("parent_disagreement", +1.0, config.beta_init_parent_disagreement))
    if not specs:
        raise ValueError("ReliabilityGateConfig has no features enabled.")
    return specs


def _inv_softplus(m):
    """Raw value r with softplus(r) ~ m (>= 0); a ~0 target magnitude maps to a
    large-negative r so beta_init=0 really starts the gate near zero."""
    m = float(m)
    return -8.0 if m <= 1e-4 else float(np.log(np.expm1(m)))


def make_reliability_features(n, var_mu, orders, global_var, config, disagreement=None):
    """Per-(row, subset) reliability features -> [B, S, F] tensor.

    Positive-valued features (in _feature_specs order): log(n+1),
    log(1 + Var(mu|D)/sigma_y^2), order, and the standardized parent-child
    disagreement d = |m - m_parent| / sqrt(Var(mu) + Var(mu_parent)). The last is
    supplied by the (hierarchical) maker; it is 0 when no parent is available.
    """
    n = n if torch.is_tensor(n) else torch.as_tensor(n, dtype=torch.float32)
    var_mu = var_mu if torch.is_tensor(var_mu) else torch.as_tensor(var_mu, dtype=torch.float32)
    orders = orders if torch.is_tensor(orders) else torch.as_tensor(orders, dtype=torch.float32)
    feats = []
    if config.use_log_n:
        feats.append(torch.log1p(n.clamp(min=0)))
    if config.use_var_mu:
        feats.append(torch.log1p(var_mu.clamp(min=0) / (float(global_var) + 1e-9)))
    if config.use_order:
        feats.append(orders.to(n.dtype)[None, :].expand_as(n))
    if config.use_parent_disagreement:
        d = torch.zeros_like(n) if disagreement is None else (
            disagreement if torch.is_tensor(disagreement)
            else torch.as_tensor(disagreement, dtype=torch.float32))
        feats.append(d.to(n.dtype).clamp(min=0))
    return torch.stack(feats, dim=-1)


class ReliabilityGatedWeightsModel(torch.nn.Module):
    """Global base logits eta + reliability-gate coefficients beta.

    ell_s(x) = eta_s + sum_f beta_f * feature_{f,s}(x). With constrain_signs,
    beta_f = softplus(raw_f) * sign_f, so support raises and uncertainty/order
    lower the local weight; eta is the interpretable global base.
    """

    def __init__(self, num_components, config):
        super().__init__()
        self.config = config
        self.eta = torch.nn.Parameter(torch.zeros(num_components))
        specs = _feature_specs(config)
        self.feature_names = [s[0] for s in specs]
        # `init` is a target |beta| magnitude; map through inverse-softplus when
        # sign-constrained so beta_init=0 starts the gate ~off (not softplus(0)~0.69).
        inits = [_inv_softplus(s[2]) if config.constrain_signs else s[2] for s in specs]
        self.raw_beta = torch.nn.Parameter(torch.tensor(inits, dtype=torch.float32))
        self.register_buffer("signs", torch.tensor([s[1] for s in specs], dtype=torch.float32))

    def betas(self):
        """Realized signed coefficients (positive magnitude x fixed sign when
        constrained). Penalize THESE (not raw_beta) for a clean ridge."""
        if self.config.constrain_signs:
            return F.softplus(self.raw_beta) * self.signs
        return self.raw_beta

    def forward(self, features):
        """features [B,S,F] -> row logits [B,S]."""
        return self.eta[None, :] + (features * self.betas()[None, None, :]).sum(dim=-1)


def gated_subset_mixture_neg_log_posterior(
    row_logits, base_eta, y, loc, scale2, df, mask=None, alpha=1.1,
    fallback=None, beta=None, beta_l2=0.0, reduction="mean",
):
    """NLL of the row-gated Student-t mixture + Dirichlet prior on the BASE weights
    softmax(eta) + ridge on the gate coefficients beta."""
    log_comp = student_t_logpdf(y.unsqueeze(1), loc, scale2, df)          # [B,S]
    if mask is not None:
        neg_inf = torch.finfo(row_logits.dtype).min
        ml = row_logits.masked_fill(~mask, neg_inf)
        log_tilde = ml - torch.logsumexp(ml, dim=1, keepdim=True)          # masked row-softmax
        log_wpi = (log_comp + log_tilde).masked_fill(~mask, neg_inf)
        log_px = torch.logsumexp(log_wpi, dim=1)
        if fallback is not None:
            loc0, s20, df0 = fallback
            fb = student_t_logpdf(y, torch.as_tensor(loc0), torch.as_tensor(s20), torch.as_tensor(df0))
            log_px = torch.where(~mask.any(dim=1), fb, log_px)
    else:
        log_tilde = row_logits - torch.logsumexp(row_logits, dim=1, keepdim=True)
        log_px = torch.logsumexp(log_comp + log_tilde, dim=1)

    nll = -log_px.sum() if reduction == "sum" else -log_px.mean()
    log_base = torch.log_softmax(base_eta, dim=0)
    if torch.is_tensor(alpha):
        log_prior = ((alpha.to(log_base.dtype) - 1.0) * log_base).sum()
    else:
        log_prior = (alpha - 1.0) * log_base.sum()
    if reduction == "mean":
        log_prior = log_prior / y.size(0)
    reg = beta_l2 * (beta ** 2).sum() if beta is not None else 0.0
    return nll - log_prior + reg


class ReliabilityGatedPredictor(SubsetMixturePredictor):
    """SubsetMixturePredictor whose weights are row-specific reliability-gated.

    Overrides only `_components` to replace the global-weight `tilde` with the
    gated row-softmax; everything else (predict, four-part variance, nll, crps,
    interval, calibration, explain) is inherited unchanged. Term-D (weight
    uncertainty) is unavailable here (Laplace over (eta,beta) is not implemented),
    so intervals use the A+B+C exact-mixture variance.
    """

    def __init__(self, subset_maker, gated_model, config, global_var, orders):
        self.subset_maker = subset_maker
        self.config = config
        self.global_var = float(global_var)
        self.orders = orders if torch.is_tensor(orders) else torch.as_tensor(orders, dtype=torch.float32)
        self.eta = gated_model.eta.detach()
        self.beta = gated_model.betas().detach()
        self.subsets = subset_maker.subsets
        self.weight_vector = torch.softmax(self.eta, dim=0).float()        # base weights (diagnostics)

    def _components(self, df):
        X = torch.tensor(df[self.subset_maker.subset_features].to_numpy())
        c = self.subset_maker.batch_components(X)
        mask_t = c["mask"]
        feats = make_reliability_features(c["n"], c["var_mu"], self.orders, self.global_var,
                                          self.config, disagreement=c.get("disagreement"))
        row_logits = self.eta[None, :] + (feats * self.beta[None, None, :]).sum(dim=-1)
        neg_inf = torch.finfo(row_logits.dtype).min
        tilde = torch.softmax(row_logits.masked_fill(~mask_t, neg_inf), dim=1).numpy()

        loc = c["loc"].numpy().copy(); scale2 = c["scale2"].numpy().copy()
        dfree = c["df"].numpy().copy(); e_sigma2 = c["e_sigma2"].numpy().copy()
        var_mu = c["var_mu"].numpy().copy(); n = c["n"].numpy(); mask = mask_t.numpy()
        valid_mass = (self.weight_vector.numpy()[None, :] * mask).sum(axis=1)
        none_valid = ~mask.any(axis=1)
        if none_valid.any():
            fb = self.subset_maker._fallback
            loc[none_valid, :] = float(fb["loc"][0]); scale2[none_valid, :] = float(fb["scale2"][0])
            dfree[none_valid, :] = float(fb["df"][0]); e_sigma2[none_valid, :] = float(fb["e_sigma2"][0])
            var_mu[none_valid, :] = float(fb["var_mu"][0]); tilde[none_valid, :] = 1.0 / tilde.shape[1]
        return dict(tilde=tilde, loc=loc, scale2=scale2, df=dfree, e_sigma2=e_sigma2,
                    var_mu=var_mu, mask=mask, n=n, none_valid=none_valid, valid_mass=valid_mass)
