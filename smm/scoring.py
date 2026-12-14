"""Scoring helpers shared by the kernel-cell and scalable estimators.

`interval_prob_std` gives P(zlo < Z <= zhi) for a standardized law; `log_score_terms`
turns per-row probabilities of the recorded outcome into the log score (LS). The
evaluation code in experiments/metrics.py re-exports both, so there is one copy.
"""

import numpy as np


def interval_prob_std(zlo, zhi, cdf, sf):
    """P(zlo < Z <= zhi) for a standardized law, computed from the survival function
    in the upper tail to avoid cancellation."""
    zlo, zhi = np.asarray(zlo, float), np.asarray(zhi, float)
    up = zlo > 0
    with np.errstate(invalid="ignore"):
        p = np.where(up, sf(zlo) - sf(zhi), cdf(zhi) - cdf(zlo))
    return np.maximum(p, 0.0)


def log_score_terms(prob, zero=None):
    """LS = mean -log P(recorded outcome); with a point-mass mask, also its split."""
    nl = -np.log(np.maximum(np.asarray(prob, float), 1e-300))
    out = {"LS": float(nl.mean())}
    if zero is not None:
        out.update(LS0=float(nl[zero].mean()) if zero.any() else np.nan,
                   LSpos=float(nl[~zero].mean()) if (~zero).any() else np.nan,
                   n0=int(zero.sum()))
    return out, nl
