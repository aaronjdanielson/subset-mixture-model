"""
Laplace approximation for posterior uncertainty over the mixture weights.

The posterior over the weights pi is approximated by a Gaussian over the logits
eta (pi = softmax(eta)) at the fitted estimate: the Laplace approximation in the
softmax basis (MacKay 1998, "Choice of basis for Laplace approximation", Machine
Learning 33:77-86). Changing variables from the simplex to the logits multiplies
the density by prod_s pi_s, so the log density in eta is

    log L(pi(eta)) + sum_s alpha_s log pi_s           (exponents alpha_s, not alpha_s - 1).

Its Hessian H is positive definite on every direction that changes pi (all but the
all-ones direction, along which softmax is invariant) whenever every alpha_s > 0, so
it is inverted on that subspace: a direction the data do not determine keeps the
spread of the prior rather than being dropped. Weight intervals come from draws of
eta mapped through the softmax (so they stay in [0, 1]); `Sigma_pi` = J Cov(eta) J^T
(J the softmax Jacobian) is the delta-method covariance used for the fitted-mean
sensitivity D.

Earlier versions took the curvature of the MAP objective (exponents alpha_s - 1)
and a pseudo-inverse that discarded flat directions. With a flat likelihood that gave
a variance of 1.25 for a weight in [0, 1] at alpha0 = 0.1, and zero at alpha0 = 0.
"""

import numpy as np
import torch

from .model import subset_mixture_neg_log_posterior


def compute_logit_covariance(eta_hat, cf, alpha, tol_rel: float = 1e-10):
    """Laplace covariance of the logits eta [|S|, |S|] (float64), in the softmax basis.

    Args:
        eta_hat: [|S|] fitted logits (tensor).
        cf: dict from `crossfit.crossfit_components` (loc, scale2, df, mask, y, fallback).
        alpha: scalar or [|S|] Dirichlet exponents of the weight prior.
        tol_rel: eigenvalues of the restricted Hessian are floored at tol_rel times the
            largest, so a (numerically) flat direction gets a very large variance.
    """
    eta = eta_hat.detach().double().clone().requires_grad_(True)
    loc = cf["loc"].double(); s2 = cf["scale2"].double(); dfree = cf["df"].double()
    mask = cf["mask"]; y = cf["y"].double()
    fb = cf["fallback"]
    al = alpha.double() if torch.is_tensor(alpha) else float(alpha)

    def f(e):        # -log density of eta: alpha + 1 in the (alpha - 1) parametrization
        return subset_mixture_neg_log_posterior(
            e, y, loc, s2, dfree, mask=mask, alpha=al + 1.0, fallback=fb, reduction="sum")

    H = torch.autograd.functional.hessian(f, eta)          # [S, S]
    H = 0.5 * (H + H.T)
    S = H.shape[0]
    if S == 1:
        return torch.zeros(1, 1, dtype=torch.float64)
    # orthonormal basis Q of the sum-zero subspace (the directions that change pi)
    _, V = torch.linalg.eigh(torch.eye(S, dtype=torch.float64) - 1.0 / S)
    Q = V[:, 1:]
    w, U = torch.linalg.eigh(Q.T @ H @ Q)
    w = torch.clamp(w, min=float(tol_rel * max(w.max().item(), 1e-300)))
    QU = Q @ U
    cov = (QU / w) @ QU.T
    return 0.5 * (cov + cov.T)


def compute_posterior_covariance(eta_hat, cf, alpha, tol_rel: float = 1e-10, cov_eta=None):
    """Sigma_pi = J Cov(eta) J^T: delta-method covariance of the weights pi [|S|, |S|]
    (float32), from the softmax-basis Laplace approximation (`compute_logit_covariance`)."""
    if cov_eta is None:
        cov_eta = compute_logit_covariance(eta_hat, cf, alpha, tol_rel)
    pi = torch.softmax(eta_hat.detach().double(), dim=0)
    J = torch.diag(pi) - torch.outer(pi, pi)               # softmax Jacobian
    Sigma_pi = J @ cov_eta @ J.T
    return (0.5 * (Sigma_pi + Sigma_pi.T)).float()


def sample_weights(eta_hat, cov_eta, n_draws=2000, seed=0):
    """Draws of the weights pi [n_draws, |S|] (float32) from the Laplace approximation:
    eta ~ N(eta_hat, Cov(eta)) mapped through the softmax."""
    eta = np.asarray(eta_hat.detach().double() if torch.is_tensor(eta_hat) else eta_hat, float)
    cov = np.asarray(cov_eta.double() if torch.is_tensor(cov_eta) else cov_eta, float)
    w, V = np.linalg.eigh(cov)
    L = V * np.sqrt(np.clip(w, 0.0, None))
    rng = np.random.default_rng(seed)
    out = np.empty((n_draws, len(eta)), np.float32)
    for a in range(0, n_draws, 256):
        z = eta[None, :] + rng.standard_normal((min(256, n_draws - a), len(eta))) @ L.T
        z -= z.max(axis=1, keepdims=True)
        e = np.exp(z)
        out[a:a + len(z)] = e / e.sum(axis=1, keepdims=True)
    return out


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
