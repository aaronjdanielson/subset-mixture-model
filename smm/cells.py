"""
Conjugate Normal-Inverse-Gamma (NIG) cell model and Student-t component math.

This module implements the principled cell model of the Subset Mixture Model
(SMM). Each subset cell is modeled as Gaussian data with a Normal-Inverse-Gamma
prior on (mu, sigma^2); the posterior predictive of a new response in the cell
is Student-t (Theorem "Student-t posterior predictive" in the paper):

    (mu, sigma^2) ~ NIG(m0, kappa0, a0, b0)
    posterior     NIG(m_n, kappa_n, a_n, b_n) given (n, ybar, S)
    predictive    t_{2 a_n}( m_n,  b_n (kappa_n + 1) / (a_n kappa_n) )

with sufficient statistics
    n    = cell size,
    ybar = cell mean,
    S    = sum of squared deviations = sum_i (y_i - ybar)^2.

The plug-in Gaussian component of the first version of the method is recovered
as the limit kappa0 -> 0, a0, b0 -> 0 (see `plugin_limit`), which this module
supports so the plug-in path remains reachable as an ablation.

Empirical-Bayes hyperparameters (default): match the prior to the global
marginal moments of the target,
    m0 = global mean,
    a0 = 2                      (weakly informative; finite prior variance),
    b0 = (a0 - 1) * global_var  = global_var   (so E[sigma^2] = global_var),
    kappa0 = shrinkage strength (the one substantive hyperparameter).
"""

import math
from dataclasses import dataclass

import numpy as np
import torch


# --------------------------------------------------------------------------- #
#  Hyperparameters
# --------------------------------------------------------------------------- #
@dataclass
class NIGPrior:
    """Normal-Inverse-Gamma prior hyperparameters (m0, kappa0, a0, b0)."""

    m0: float
    kappa0: float
    a0: float
    b0: float

    @classmethod
    def empirical_bayes(cls, y, kappa0: float = 1.0, a0: float = 2.0):
        """
        Build an empirical-Bayes prior by moment-matching the global marginal.

        E[sigma^2] = b0 / (a0 - 1) = Var(y)  ->  b0 = (a0 - 1) * Var(y).
        The prior mean m0 is the global mean of y. `kappa0` (the prior
        pseudo-count / shrinkage strength) is the one substantive knob.
        """
        y = np.asarray(y, dtype=float)
        y = y[~np.isnan(y)]
        global_mean = float(y.mean())
        global_var = float(y.var(ddof=0))
        if not np.isfinite(global_var) or global_var <= 0:
            global_var = 1.0
        if a0 <= 1.0:
            raise ValueError("a0 must be > 1 for a finite prior variance.")
        b0 = (a0 - 1.0) * global_var
        return cls(m0=global_mean, kappa0=float(kappa0), a0=float(a0), b0=b0)


# --------------------------------------------------------------------------- #
#  Conjugate update  (n, ybar, S)  ->  posterior  ->  Student-t predictive
# --------------------------------------------------------------------------- #
def nig_posterior(n, ybar, S, prior: NIGPrior):
    """
    Conjugate NIG update. Accepts scalars or numpy arrays (vectorized over cells).

    Returns (m_n, kappa_n, a_n, b_n) with the paper's formulas:
        kappa_n = kappa0 + n
        m_n     = (kappa0 m0 + n ybar) / (kappa0 + n)
        a_n     = a0 + n / 2
        b_n     = b0 + S/2 + (kappa0 n) / (2 (kappa0 + n)) (ybar - m0)^2
    """
    n = np.asarray(n, dtype=float)
    ybar = np.asarray(ybar, dtype=float)
    S = np.asarray(S, dtype=float)

    kappa_n = prior.kappa0 + n
    m_n = (prior.kappa0 * prior.m0 + n * ybar) / kappa_n
    a_n = prior.a0 + n / 2.0
    denom = np.where(kappa_n > 0, 2.0 * kappa_n, 1.0)
    b_n = (
        prior.b0
        + 0.5 * S
        + (prior.kappa0 * n) / denom * (ybar - prior.m0) ** 2
    )
    return m_n, kappa_n, a_n, b_n


def student_t_params(n, ybar, S, prior: NIGPrior):
    """
    Posterior-predictive Student-t parameters for each cell.

    Returns a dict of numpy arrays:
        loc   = m_n                                  (location)
        scale2 = b_n (kappa_n + 1) / (a_n kappa_n)    (squared scale, tau^2)
        df    = 2 a_n                                (degrees of freedom, nu)
    plus the two moment pieces used by the four-part variance decomposition:
        e_sigma2 = b_n / (a_n - 1)                   E[sigma^2 | D]  (within-cell)
        var_mu   = b_n / (kappa_n (a_n - 1))         Var(mu | D)     (cell-estimation)
    """
    m_n, kappa_n, a_n, b_n = nig_posterior(n, ybar, S, prior)
    scale2 = b_n * (kappa_n + 1.0) / (a_n * kappa_n)
    df = 2.0 * a_n
    e_sigma2 = b_n / (a_n - 1.0)
    var_mu = b_n / (kappa_n * (a_n - 1.0))
    return {
        "loc": m_n,
        "scale2": scale2,
        "df": df,
        "e_sigma2": e_sigma2,
        "var_mu": var_mu,
    }


def student_t_params_from_arrays(n, ybar, S, m0, kappa0, a0, b0):
    """
    Posterior-predictive Student-t parameters with PER-CELL NIG prior arrays.

    Identical NIG posterior and predictive math as `student_t_params`, but the
    prior location ``m0``, pseudo-count ``kappa0``, and scale ``b0`` may vary per
    cell (arrays), while ``a0`` is a shared scalar (a0 > 1). This is the vectorized
    core used by hierarchical parent-centered shrinkage, where each cell's prior is
    centered on its parent mixture: m0 = parent mean, b0 = (a0-1) * parent variance.
    """
    n = np.asarray(n, float); ybar = np.asarray(ybar, float); S = np.asarray(S, float)
    m0 = np.asarray(m0, float); kappa0 = np.asarray(kappa0, float); b0 = np.asarray(b0, float)
    kappa_n = kappa0 + n
    m_n = (kappa0 * m0 + n * ybar) / kappa_n
    a_n = a0 + n / 2.0
    b_n = b0 + 0.5 * S + (kappa0 * n) / (2.0 * kappa_n) * (ybar - m0) ** 2
    scale2 = b_n * (kappa_n + 1.0) / (a_n * kappa_n)
    return {
        "loc": m_n,
        "scale2": scale2,
        "df": 2.0 * a_n,
        "e_sigma2": b_n / (a_n - 1.0),
        "var_mu": b_n / (kappa_n * (a_n - 1.0)),
    }


def plugin_params(ybar, var, eps: float = 1e-9):
    """
    Plug-in Gaussian component parameters (the first-version ablation).

    A Gaussian is a Student-t with df = inf; we return a large finite df so the
    same Student-t code path evaluates it. loc = ybar, scale2 = var.
    """
    ybar = np.asarray(ybar, dtype=float)
    var = np.asarray(var, dtype=float)
    scale2 = np.maximum(var, eps)
    return {
        "loc": ybar,
        "scale2": scale2,
        "df": np.full_like(ybar, 1e8),
        "e_sigma2": scale2,
        "var_mu": np.zeros_like(ybar),  # plug-in omits cell-estimation error
    }


# --------------------------------------------------------------------------- #
#  Student-t density / cdf  (torch for training, numpy for inference)
# --------------------------------------------------------------------------- #
# Components with df at or above this threshold are evaluated with the exact
# Gaussian density. The plug-in Gaussian is stored as a Student-t with df=1e8;
# in float32, (df/2 + 1/2) and df/2 round to the same number there, so the
# Student-t normalizer lgamma((df+1)/2) - lgamma(df/2) collapses from ~8.86 to 0
# and inflates the NLL by ~8.86 nats. The t-to-Gaussian error at df >= 1e7 is
# O(z^4 / df), far below reporting precision.
GAUSSIAN_DF = 1e7


def student_t_logpdf(y, loc, scale2, df):
    """
    Log density of a location-scale Student-t, elementwise (torch).

    log t_nu(y | loc, s^2) =
        lgamma((nu+1)/2) - lgamma(nu/2) - 0.5 log(nu pi s^2)
        - (nu+1)/2 * log(1 + (y-loc)^2 / (nu s^2)).

    The lgamma difference is computed in float64 (it cancels catastrophically in
    float32 for large nu), and components with nu >= GAUSSIAN_DF use the exact
    Gaussian log density.
    """
    df = torch.as_tensor(df, dtype=torch.as_tensor(scale2).dtype)
    z2 = (y - loc) ** 2 / scale2
    half_df = 0.5 * df
    hd = half_df.double()
    log_norm = (torch.lgamma(hd + 0.5) - torch.lgamma(hd)).to(z2.dtype)
    t_lp = (
        log_norm
        - 0.5 * torch.log(df * math.pi * scale2)
        - (half_df + 0.5) * torch.log1p(z2 / df)
    )
    gauss_lp = -0.5 * torch.log(2.0 * math.pi * scale2) - 0.5 * z2
    return torch.where(df >= GAUSSIAN_DF, gauss_lp, t_lp)


def student_t_logpdf_np(y, loc, scale2, df):
    """Numpy version of `student_t_logpdf` (for inference / scoring), in float64."""
    from scipy.special import gammaln

    y, loc, scale2, df = (np.asarray(a, dtype=np.float64) for a in (y, loc, scale2, df))
    z2 = (y - loc) ** 2 / scale2
    half_df = 0.5 * df
    t_lp = (
        gammaln(half_df + 0.5)
        - gammaln(half_df)
        - 0.5 * np.log(df * np.pi * scale2)
        - (half_df + 0.5) * np.log1p(z2 / df)
    )
    gauss_lp = -0.5 * np.log(2.0 * np.pi * scale2) - 0.5 * z2
    return np.where(df >= GAUSSIAN_DF, gauss_lp, t_lp)


def student_t_cdf_np(y, loc, scale2, df):
    """CDF of a location-scale Student-t (numpy, via scipy), in float64."""
    from scipy.stats import norm as _norm, t as _t

    y, loc, scale2, df = (np.asarray(a, dtype=np.float64) for a in (y, loc, scale2, df))
    z = (y - loc) / np.sqrt(scale2)
    return np.where(df >= GAUSSIAN_DF, _norm.cdf(z), _t.cdf(z, df=np.minimum(df, GAUSSIAN_DF)))
