"""
Centralized metrics and canonical predictive scoring for all SMM experiments.

Every method (SMM or baseline) produces a `Predictive`, and `score()` computes
the full metric set through one code path so that distributional, residual-std,
and conformal methods are handled uniformly and tagged. This is the single
metric definition the whole pipeline uses (no per-script reinvention).
"""

from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


# --- point metrics ----------------------------------------------------------
def rmse(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.sqrt(np.mean((y - yhat) ** 2)))


def mae(y, yhat):
    y, yhat = np.asarray(y, float), np.asarray(yhat, float)
    return float(np.mean(np.abs(y - yhat)))


# --- Gaussian probabilistic metrics -----------------------------------------
def gaussian_nll(y, mean, std):
    std = np.maximum(np.asarray(std, float), 1e-9)
    return float(-norm.logpdf(np.asarray(y, float), loc=mean, scale=std).mean())


def crps_gaussian(y, mean, std):
    """Closed-form CRPS for N(mean, std^2). Lower is better."""
    std = np.maximum(np.asarray(std, float), 1e-9)
    z = (np.asarray(y, float) - np.asarray(mean, float)) / std
    return float(np.mean(std * (z * (2 * norm.cdf(z) - 1)
                                + 2 * norm.pdf(z) - 1.0 / np.sqrt(np.pi))))


# --- log score of the recorded outcome -------------------------------------
# interval_prob_std and log_score_terms live in the package (smm/scoring.py), which
# the kernel-cell and scalable estimators use; they are re-exported here unchanged.
from smm.scoring import interval_prob_std, log_score_terms  # noqa: E402,F401


def gaussian_interval_prob(lo, hi, mean, std):
    std = np.maximum(np.asarray(std, float), 1e-12)
    return interval_prob_std((lo - mean) / std, (hi - mean) / std, norm.cdf, norm.sf)


def smm_interval_prob(smm, df, lo, hi):
    """P(lo < Y <= hi | x) under a fitted SMM's Student-t mixture, per component."""
    from scipy.stats import t as student_t
    c = smm.predictor_._components(smm._prep(df))
    p = np.zeros(len(lo))
    for s in range(c["loc"].shape[1]):
        loc = c["loc"][:, s].astype(float); sd = np.sqrt(c["scale2"][:, s].astype(float))
        nu = c["df"][:, s].astype(float)
        zl, zh = (lo - loc) / sd, (hi - loc) / sd
        gauss = nu >= 1e7
        pt = interval_prob_std(zl, zh, lambda z: student_t.cdf(z, np.minimum(nu, 1e7)),
                               lambda z: student_t.sf(z, np.minimum(nu, 1e7)))
        pg = interval_prob_std(zl, zh, norm.cdf, norm.sf)
        p += c["tilde"][:, s].astype(float) * np.where(gauss, pg, pt)
    return p


# --- interval metrics -------------------------------------------------------
def interval_score(y, lo, hi, alpha=0.05):
    """Winkler interval score for a (1-alpha) interval [lo, hi]. Lower is better."""
    y, lo, hi = np.asarray(y, float), np.asarray(lo, float), np.asarray(hi, float)
    width = hi - lo
    penalty = (2.0 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return float(np.mean(width + penalty))


def coverage_interval(y, lo, hi):
    y = np.asarray(y, float)
    return float(np.mean((y >= np.asarray(lo, float)) & (y <= np.asarray(hi, float))))


def mean_width(lo, hi):
    return float(np.mean(np.asarray(hi, float) - np.asarray(lo, float)))


# --- canonical predictive object + scoring ----------------------------------
KIND_DISTRIBUTIONAL = "distributional"   # models a full predictive distribution
KIND_RESIDUAL = "residual"               # heuristic: point + residual-std Gaussian
KIND_CONFORMAL = "conformal"             # split-conformal interval
KIND_MIXTURE = "mixture"                 # SMM exact Student-t mixture


@dataclass
class Predictive:
    mean: np.ndarray
    std: object = None            # Gaussian std (distributional / residual)
    lo: object = None             # conformal lower
    hi: object = None             # conformal upper
    kind: str = KIND_DISTRIBUTIONAL
    smm: object = None            # fitted SMM (kind == mixture) for exact scoring
    df: object = None             # test frame (kind == mixture)


def score(pred: Predictive, y, level: float = 0.95, bins=None, zero=None) -> dict:
    """Full metric dict for one predictive at coverage `level` (default 95%).
    bins = (lo, hi) recorded-outcome intervals adds the log score of the recorded
    outcome (LS; and LS0 / LSpos for a point-mass mask `zero`)."""
    y = np.asarray(y, float)
    mean = np.asarray(pred.mean, float)
    z = norm.ppf(0.5 + level / 2.0)
    alpha = 1.0 - level
    out = {"kind": pred.kind, "RMSE": rmse(y, mean), "MAE": mae(y, mean)}

    if pred.kind == KIND_MIXTURE and pred.smm is not None:
        lo, hi = pred.smm.interval(pred.df, level=level)
        out.update(NLL=pred.smm.nll(pred.df, y), CRPS=pred.smm.crps(pred.df, y),
                   Cov95=coverage_interval(y, lo, hi),
                   IS95=interval_score(y, lo, hi, alpha), Width=mean_width(lo, hi))
    elif pred.std is not None:
        std = np.asarray(pred.std, float)
        lo, hi = mean - z * std, mean + z * std
        out.update(NLL=gaussian_nll(y, mean, std), CRPS=crps_gaussian(y, mean, std),
                   Cov95=coverage_interval(y, lo, hi),
                   IS95=interval_score(y, lo, hi, alpha), Width=mean_width(lo, hi))
    elif pred.lo is not None:
        lo, hi = np.asarray(pred.lo, float), np.asarray(pred.hi, float)
        std = np.maximum((hi - lo) / (2 * z), 1e-9)   # inferred sigma for NLL/CRPS
        out.update(NLL=gaussian_nll(y, mean, std), CRPS=crps_gaussian(y, mean, std),
                   Cov95=coverage_interval(y, lo, hi),
                   IS95=interval_score(y, lo, hi, alpha), Width=mean_width(lo, hi))
    else:
        out.update(NLL=np.nan, CRPS=np.nan, Cov95=np.nan, IS95=np.nan, Width=np.nan)
    if bins is not None:
        lo_b, hi_b = bins
        if pred.kind == KIND_MIXTURE and pred.smm is not None:
            prob = smm_interval_prob(pred.smm, pred.df, lo_b, hi_b)
        elif pred.std is not None:
            prob = gaussian_interval_prob(lo_b, hi_b, mean, pred.std)
        elif pred.lo is not None:
            sd = np.maximum((np.asarray(pred.hi, float) - np.asarray(pred.lo, float)) / (2 * z), 1e-9)
            prob = gaussian_interval_prob(lo_b, hi_b, mean, sd)
        else:
            prob = None
        if prob is not None:
            out.update(log_score_terms(prob, zero)[0])
    return out


def calibration_curve(pred: Predictive, y, levels=(0.5, 0.8, 0.9, 0.95, 0.99)) -> list:
    """Empirical coverage at several nominal levels (reliability diagram source)."""
    y = np.asarray(y, float)
    rows = []
    for lv in levels:
        s = score(pred, y, level=lv)
        rows.append({"nominal": lv, "empirical": s["Cov95"]})  # Cov95 key = coverage at `lv`
    return rows


def stratified_by_support(y, mean, lo, hi, support, bins=((0, 2), (3, 5), (6, 10), (11, 1e9))):
    """
    Refinement #3: calibration/sharpness stratified by cell support.

    `support[i]` is a per-example effective cell count (e.g. weighted-harmonic
    cell size for SMM). Returns per-bin Cov95 / IS95 / width / count so sparse
    high-order regions can be inspected directly.
    """
    y = np.asarray(y, float); mean = np.asarray(mean, float)
    lo = np.asarray(lo, float); hi = np.asarray(hi, float); support = np.asarray(support, float)
    rows = []
    for a, b in bins:
        m = (support >= a) & (support <= b)
        if m.sum() == 0:
            rows.append({"support_bin": f"{a}-{b}", "count": 0}); continue
        rows.append({
            "support_bin": f"{int(a)}-{'inf' if b > 1e8 else int(b)}",
            "count": int(m.sum()),
            "Cov95": coverage_interval(y[m], lo[m], hi[m]),
            "IS95": interval_score(y[m], lo[m], hi[m]),
            "Width": mean_width(lo[m], hi[m]),
        })
    return rows
