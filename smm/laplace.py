"""
Laplace approximation for posterior uncertainty over the mixture weights.

We approximate the posterior over the logits eta by a Gaussian at the MAP,
N(eta_hat, H^{-1}) with H the exact Hessian of the (cross-fitted) negative
log-posterior, and transport it to the simplex by the delta method,
Sigma_pi = J H^{-1} J^T with J the softmax Jacobian. H is singular along the
all-ones direction (softmax is shift-invariant); we invert on its orthogonal
complement via an eigendecomposition.
"""

import numpy as np
import torch

from .model import subset_mixture_neg_log_posterior


def compute_posterior_covariance(eta_hat, cf, alpha, tol_rel: float = 1e-8):
    """
    Sigma_pi = J H^{-1} J^T for the cross-fitted NLP Hessian at eta_hat.

    Args:
        eta_hat: [|S|] MAP logits (tensor).
        cf: dict from `crossfit.crossfit_components` (loc, scale2, df, mask, y,
            fallback).
        alpha: scalar or [|S|] order-aware prior exponents.
    Returns:
        Sigma_pi: [|S|, |S|] tensor (posterior covariance of the weights pi).
    """
    eta = eta_hat.detach().double().clone().requires_grad_(True)
    loc = cf["loc"].double(); s2 = cf["scale2"].double(); dfree = cf["df"].double()
    mask = cf["mask"]; y = cf["y"].double()
    fb = cf["fallback"]
    al = alpha.double() if torch.is_tensor(alpha) else alpha

    def f(e):
        return subset_mixture_neg_log_posterior(
            e, y, loc, s2, dfree, mask=mask, alpha=al, fallback=fb, reduction="sum"
        )

    H = torch.autograd.functional.hessian(f, eta)          # [S, S]
    H = 0.5 * (H + H.T)                                     # symmetrize

    w, V = torch.linalg.eigh(H)
    tol = torch.clamp(w.max(), min=0.0) * tol_rel + 1e-12
    inv_w = torch.where(w > tol, 1.0 / w, torch.zeros_like(w))
    H_inv = (V * inv_w) @ V.T                               # pseudo-inverse

    pi = torch.softmax(eta.detach(), dim=0)
    J = torch.diag(pi) - torch.outer(pi, pi)               # softmax Jacobian
    Sigma_pi = J @ H_inv @ J.T
    Sigma_pi = 0.5 * (Sigma_pi + Sigma_pi.T)
    return Sigma_pi.float()


def predict_with_uncertainty(predictor, sigma_pi, df, return_components: bool = False):
    """
    Predictive mean and standard deviation of the fitted mixture.

    Returns (mean, std) with std^2 = A + B + C, the variance of the fitted mixture.
    If return_components, also returns aleatoric std (within-cell, term A) and
    epistemic std (cell-estimation + resolution disagreement, terms B + C). The
    fitted-mean sensitivity D under Laplace weight uncertainty is not part of std;
    get it from `predictor.predictive_variance(df, sigma_pi, return_components=True)["D"]`
    (see `SubsetMixturePredictor._variance`).
    """
    comp = predictor.predictive_variance(df, sigma_pi=sigma_pi, return_components=True)
    mean = comp["mean"]
    std = np.sqrt(np.maximum(comp["total"], 0.0))
    if not return_components:
        return mean, std
    aleatoric = np.sqrt(np.maximum(comp["A"], 0.0))
    epistemic = np.sqrt(np.maximum(comp["B"] + comp["C"], 0.0))
    return mean, std, aleatoric, epistemic


def coverage(y_true, y_mean, y_std, level: float = 0.95):
    """Empirical coverage of the Gaussian-approx interval mean +/- z * std."""
    from scipy.stats import norm

    z = norm.ppf(0.5 + level / 2.0)
    y_true = np.asarray(y_true); y_mean = np.asarray(y_mean); y_std = np.asarray(y_std)
    inside = np.abs(y_true - y_mean) <= z * y_std
    return float(inside.mean())
