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


_GL_X, _GL_W = np.polynomial.legendre.leggauss(40)
_GL_X, _GL_W = 0.5 * (_GL_X + 1.0), 0.5 * _GL_W              # on (0, 1)


def _ray(fun, a, c, sign, length=None):
    """Per-row integral of fun(t) [m, k] along the ray t = a + sign * u, u in (0, length)
    (length None: the half-line), by a 40-node Gauss-Legendre rule after the map
    u = c s / (1 - s), which takes polynomially decaying tails to smooth integrands."""
    a, c = np.asarray(a, float), np.asarray(c, float)
    smax = np.ones_like(a) if length is None else length / (c + length)
    s = smax[:, None] * _GL_X[None, :]                       # [m, k]
    t = a[:, None] + sign * c[:, None] * s / (1.0 - s)
    jac = c[:, None] / (1.0 - s) ** 2
    return smax * np.sum(_GL_W[None, :] * jac * fun(t), axis=1)


def _scales(tail_scale, grid, m):
    if tail_scale is None:
        return np.full(m, (float(grid[-1]) - float(grid[0])) / 10.0)
    return np.broadcast_to(np.asarray(tail_scale, float), (m,)).copy()


def crps_on_grid(F, grid, y, tail=None, tail_scale=None):
    """Per-row CRPS from CDF values F [m, T] on a grid fixed in advance (by the training
    data, never by the outcomes being scored, so one row's score cannot depend on
    another's). Trapezoid rule on the grid.

    Beyond the grid: `tail(t, rows)` gives the CDF of rows `rows` (an index array) at
    points t [len(rows), k] outside the grid. With it, the two outer half-lines, and the
    stretch to y when y lies outside the grid, are integrated by Gauss-Legendre rules on
    mapped rays (scale `tail_scale` [m], default a tenth of the grid's span), so a
    heavy-tailed component is not truncated. Without it, F is held at its end values
    (exact when no mass lies beyond the grid)."""
    y = np.asarray(y, float)
    f = (F - (grid[None, :] >= y[:, None])) ** 2
    out = np.sum(0.5 * (f[:, 1:] + f[:, :-1]) * np.diff(grid), axis=1)
    g0, g1 = float(grid[0]), float(grid[-1])
    # the cell holding y: integrate F^2 up to y and (1 - F)^2 after it (F linear on the
    # cell), not one trapezoid across the jump of the indicator
    r = np.flatnonzero((y > g0) & (y < g1))
    if r.size:
        k = np.searchsorted(grid, y[r], side="right") - 1
        a, b = grid[k], grid[k + 1]
        Fa, Fb = F[r, k], F[r, k + 1]
        Fy = Fa + (Fb - Fa) * (y[r] - a) / (b - a)
        out[r] += (0.5 * (y[r] - a) * (Fa ** 2 + Fy ** 2)
                   + 0.5 * (b - y[r]) * ((1.0 - Fy) ** 2 + (1.0 - Fb) ** 2)
                   - 0.5 * (b - a) * (f[r, k] + f[r, k + 1]))
    if tail is None:
        out = out + np.where(y < g0, (g0 - y) * (1.0 - F[:, 0]) ** 2, 0.0)
        return out + np.where(y > g1, (y - g1) * F[:, -1] ** 2, 0.0)
    m = len(y)
    c = _scales(tail_scale, grid, m)
    allr = np.arange(m)
    # above max(y, g1): int S^2; below min(y, g0): int F^2
    out += _ray(lambda t: (1.0 - tail(t, allr)) ** 2, np.maximum(y, g1), c, +1.0)
    out += _ray(lambda t: tail(t, allr) ** 2, np.minimum(y, g0), c, -1.0)
    # y > g1: int_{g1}^{y} F^2 = (y - g1) - int_{g1}^{y} S (1 + F)
    r = np.flatnonzero(y > g1)
    if r.size:
        out[r] += (y[r] - g1) - _ray(lambda t: (1.0 - tail(t, r)) * (1.0 + tail(t, r)),
                                     np.full(r.size, g1), c[r], +1.0, length=y[r] - g1)
    # y < g0: int_{y}^{g0} S^2 = (g0 - y) - int_{y}^{g0} F (2 - F)
    r = np.flatnonzero(y < g0)
    if r.size:
        out[r] += (g0 - y[r]) - _ray(lambda t: tail(t, r) * (2.0 - tail(t, r)),
                                     np.full(r.size, g0), c[r], -1.0, length=g0 - y[r])
    return out


def crps_standardized(cdf, y, mean, std, dens_y, grid_size=512, span=10.0):
    """Per-row CRPS of continuous predictive distributions with CDF `cdf(t, rows)` (the
    CDF of rows `rows`, an index array, at points t [len(rows), k]), mean `mean`,
    standard deviation `std` and density `dens_y` at the outcome y.

    The integral of (F(t) - 1{t >= y})^2 is taken on the standardized scale
    z = (t - mean) / std by `crps_on_grid`: the trapezoid rule on `grid_size` points over
    [-span, span], with the cell holding y split at y, and Gauss-Legendre rules beyond
    the grid. Its leading error is then removed (Euler-Maclaurin): on each side of y the
    trapezoid rule overstates the integral by h^2/12 times the change in the integrand's
    slope, which jumps by 2 g(z_y) at y (g the standardized density, std * dens_y) and is
    about zero at the grid's ends. Used by the Student-t mixtures of `SMM`/`HRSMM` and
    `smm.scalable.StudentHSMM`, whose CRPS has no closed form."""
    y, mean, std = (np.asarray(a, float) for a in (y, mean, std))
    z = np.linspace(-span, span, grid_size)
    rows = np.arange(len(y))
    G = cdf(mean[:, None] + std[:, None] * z[None, :], rows)

    def tail(t, r):
        return cdf(mean[r, None] + std[r, None] * t, r)

    zy = (y - mean) / std
    integral = crps_on_grid(G, z, zy, tail=tail, tail_scale=np.ones(len(y)))
    h = z[1] - z[0]
    g = std * np.asarray(dens_y, float)
    integral = integral - np.where(np.abs(zy) < span, h * h / 6.0 * g, 0.0)
    return std * integral


def quantile_on_grid(F, grid, q, tail=None, tail_scale=None, iters=100):
    """Per-row q-quantile of the CDF F [m, T] on `grid` (linear interpolation). A
    quantile beyond an end of the grid is found by bisection on `tail` (see
    `crps_on_grid`); without `tail` it is clipped to that end."""
    T = F.shape[1]
    Fs = F + 1e-12 * np.arange(T)[None, :]                  # strictly increasing for interp
    out = np.array([np.interp(q, fr, grid) for fr in Fs])
    if tail is None:
        return out
    g0, g1 = float(grid[0]), float(grid[-1])
    c = _scales(tail_scale, grid, len(out))
    for side, rows in ((+1, np.flatnonzero(F[:, -1] < q)), (-1, np.flatnonzero(F[:, 0] > q))):
        if rows.size == 0:
            continue
        end = np.full(rows.size, g1 if side > 0 else g0)
        step = c[rows].copy()
        for _ in range(200):                                # widen until bracketed
            Fb = tail(end[:, None] + side * step[:, None], rows)[:, 0]
            done = (Fb >= q) if side > 0 else (Fb <= q)
            if done.all():
                break
            step = np.where(done, step, 2.0 * step)
        lo, hi = (end, end + step) if side > 0 else (end - step, end)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            above = tail(mid[:, None], rows)[:, 0] > q
            hi = np.where(above, mid, hi); lo = np.where(above, lo, mid)
        out[rows] = 0.5 * (lo + hi)
    return out


def kernel_root_tail(mass, grid, r=None, loc=None, scale=None, nu=None):
    """Tail CDF (for `crps_on_grid` / `quantile_on_grid`) of a kernel-cell predictive:
    Gaussian kernels at the training outcomes, total mass `mass` [m], plus a Student-t
    root (share r, location loc, scale, df nu; r None: no root). The grid reaches at
    least 6 h beyond every training outcome, so beyond it the kernels hold their total
    mass (to within Phi(-6)) and only the root's distribution function moves."""
    from scipy.stats import t as student_t
    g1 = float(grid[-1])
    mass = np.asarray(mass, float)

    def tail(t, rows):
        F = np.where(t >= g1, mass[rows, None], 0.0)
        if r is not None:
            F = F + r[rows, None] * student_t.cdf(t, nu, loc[rows, None], scale[rows, None])
        return F
    return tail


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
