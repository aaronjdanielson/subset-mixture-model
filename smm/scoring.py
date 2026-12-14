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


def crps_on_grid(F, grid, y):
    """Per-row CRPS from CDF values F [m, T] on a grid fixed in advance (by the training
    data, never by the outcomes being scored, so one row's score cannot depend on
    another's). Trapezoid rule on the grid; for y beyond an end of the grid, the
    stretch from that end to y is added with F held at its end value."""
    y = np.asarray(y, float)
    f = (F - (grid[None, :] >= y[:, None])) ** 2
    out = np.sum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(grid), axis=1)
    out = out + np.where(y < grid[0], (grid[0] - y) * (1.0 - F[:, 0]) ** 2, 0.0)
    return out + np.where(y > grid[-1], (y - grid[-1]) * F[:, -1] ** 2, 0.0)


def outcome_free_grid(ytr, h, T):
    """The evaluation grid of the kernel-cell estimators: the training range widened by
    max(6 h, 3 sd(y_train)) on each side."""
    span = max(6 * h, 3 * np.std(ytr))
    return np.linspace(np.min(ytr) - span, np.max(ytr) + span, T)


def log_score_terms(prob, zero=None):
    """LS = mean -log P(recorded outcome); with a point-mass mask, also its split."""
    nl = -np.log(np.maximum(np.asarray(prob, float), 1e-300))
    out = {"LS": float(nl.mean())}
    if zero is not None:
        out.update(LS0=float(nl[zero].mean()) if zero.any() else np.nan,
                   LSpos=float(nl[~zero].mean()) if (~zero).any() else np.nan,
                   n0=int(zero.sum()))
    return out, nl
