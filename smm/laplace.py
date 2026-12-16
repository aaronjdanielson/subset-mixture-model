"""
Laplace approximation for posterior uncertainty over the mixture weights.

The posterior over the weights pi is approximated by a Gaussian over the logits
eta (pi = softmax(eta)): the Laplace approximation in the softmax basis (MacKay 1998,
"Choice of basis for Laplace approximation", Machine Learning 33:77-86). Changing
variables from the simplex to the logits multiplies the density by prod_s pi_s, so the
log density in eta is

    log L(pi(eta)) + sum_s alpha_s log pi_s           (exponents alpha_s, not alpha_s - 1),

L the cross-fitted mixture likelihood. The Gaussian is centred at the mode of this
density (`laplace_logits`: damped Newton steps from the fitted logits), not at the
fitted logits, which maximize the simplex density (exponents alpha_s - 1) or an
early-stopped approximation to it. With diffuse weights the two can differ markedly,
so a fitted weight need not lie inside its posterior interval.

The Hessian (analytic, `LogitPosterior`) is positive definite on every direction that
changes pi (all but the all-ones direction, along which softmax is invariant) whenever
every alpha_s > 0, so it is inverted on that subspace: a direction the data do not
determine keeps the spread of the prior rather than being dropped. Weight intervals
come from draws of eta mapped through the softmax (so they stay in [0, 1]);
`sample_weights(..., post=...)` can reweight them by the exact density (importance
resampling), which is accurate when its effective sample size is adequate (typically
with few subsets). `Sigma_pi` = J Cov(eta) J^T (J the softmax Jacobian at the mode) is
the delta-method covariance used for the fitted-mean sensitivity D.

Earlier versions took the curvature of the MAP objective (exponents alpha_s - 1)
and a pseudo-inverse that discarded flat directions. With a flat likelihood that gave
a variance of 1.25 for a weight in [0, 1] at alpha0 = 0.1, and zero at alpha0 = 0.
Before recentring, the approximation sat at the fitted logits: in a two-subset example
the 2.5% quantile of a weight was 0.68 against an exact 0.93 (0.88 recentred, 0.93
with importance resampling).
"""

import numpy as np
import torch


class LogitPosterior:
    """The working posterior of the logits eta given the cross-fitted component densities:

        log p(eta) = sum_i log( sum_{s valid at i} pi_s f_is / sum_{s valid at i} pi_s )
                     + sum_s alpha_s log pi_s + const,        pi = softmax(eta),

    i.e. the fitting objective (Dirichlet exponents alpha_s - 1 on the simplex) carried to
    the logits, whose Jacobian adds one to each exponent. Rows with no valid component
    do not depend on eta and are dropped. Gradient and Hessian are analytic: per row,
    (diag q - q q^T) - (diag rho - rho rho^T) with q the weights renormalized over the
    valid components and rho the responsibilities.
    """

    def __init__(self, cf, alpha, chunk_elems=4_000_000):
        from .cells import student_t_logpdf_np
        mask = cf["mask"].numpy().astype(bool)
        keep = mask.any(axis=1)
        y = cf["y"].numpy().astype(np.float64)[keep]
        loc, s2, dfree = (cf[k].numpy().astype(np.float64)[keep] for k in ("loc", "scale2", "df"))
        self.M = mask[keep]
        ll = np.where(self.M, student_t_logpdf_np(y[:, None], loc, np.where(self.M, s2, 1.0),
                                                  np.where(self.M, dfree, 1.0)), -np.inf)
        self.m = ll.max(axis=1)                            # per-row shift (finite: keep)
        self.Fx = np.where(self.M, np.exp(ll - self.m[:, None]), 0.0)   # [n, S], max 1
        S = mask.shape[1]
        a = alpha.detach().numpy() if torch.is_tensor(alpha) else alpha
        self.alpha = np.broadcast_to(np.asarray(a, np.float64), (S,)).copy()
        self.S = S
        self.chunk = max(1, int(chunk_elems // max(S, 1)))

    def _rows(self):
        n = self.Fx.shape[0]
        for a in range(0, n, self.chunk):
            yield slice(a, min(n, a + self.chunk))

    def value_grad_hess(self, eta, hess=True):
        """-log p(eta) (up to a constant), its gradient and Hessian."""
        eta = np.asarray(eta, np.float64)
        e = np.exp(eta - eta.max()); pi = e / e.sum()
        logpi = np.log(np.maximum(pi, 1e-300))
        A = self.alpha.sum()
        f = -(self.alpha * logpi).sum()
        g = -self.alpha + A * pi
        H = A * (np.diag(pi) - np.outer(pi, pi)) if hess else None
        dsum = np.zeros(self.S)
        for sl in self._rows():
            Mf = self.M[sl] * pi                             # [c, S]: pi_s on valid cells
            Z = Mf.sum(axis=1)
            num = self.Fx[sl] * pi
            P = num.sum(axis=1)
            f -= np.sum(np.log(np.maximum(P, 1e-300)) + self.m[sl] - np.log(Z))
            q = Mf / Z[:, None]
            rho = num / np.maximum(P, 1e-300)[:, None]
            dsum += (q - rho).sum(axis=0)
            if hess:
                H += rho.T @ rho - q.T @ q
        g = g + dsum
        if hess:
            H = H + np.diag(dsum)
            H = 0.5 * (H + H.T)
        return f, g, H

    def log_density(self, E):
        """log p(eta) (up to the same constant) for a batch of logits E [B, S]."""
        E = np.asarray(E, np.float64)
        P = np.exp(E - E.max(axis=1, keepdims=True)); P /= P.sum(axis=1, keepdims=True)
        out = (self.alpha[None, :] * np.log(np.maximum(P, 1e-300))).sum(axis=1)
        for sl in self._rows():
            num = P @ self.Fx[sl].T                          # [B, c]
            Z = P @ self.M[sl].T.astype(np.float64)
            out += np.sum(np.log(np.maximum(num, 1e-300)) - np.log(Z), axis=1) + self.m[sl].sum()
        return out


def _sum_zero_basis(S):
    """Orthonormal basis [S, S-1] of the sum-zero subspace (the directions that change pi)."""
    _, V = np.linalg.eigh(np.eye(S) - 1.0 / S)
    return V[:, 1:]


def _restricted_inverse(H, Q, tol_rel):
    w, U = np.linalg.eigh(Q.T @ H @ Q)
    w = np.maximum(w, tol_rel * max(w.max(), 1e-300))
    QU = Q @ U
    cov = (QU / w) @ QU.T
    return 0.5 * (cov + cov.T)


def laplace_logits(eta_hat, cf, alpha, tol_rel: float = 1e-10, max_iter: int = 100,
                   post: "LogitPosterior" = None):
    """Laplace approximation of the logit posterior in the softmax basis (MacKay 1998).

    Centred at the mode of the logit density (exponents alpha_s, found by damped Newton
    steps on the sum-zero subspace from the fitted logits), not at the fitted logits:
    those maximize the simplex density (exponents alpha_s - 1), or are an early-stopped
    approximation to it.

    Returns (eta_mode [S] float64, Cov(eta) [S, S] float64). tol_rel floors the
    eigenvalues of the restricted Hessian at tol_rel times the largest, so a flat
    direction keeps a very large variance rather than being dropped.
    """
    eta = np.asarray(eta_hat.detach().double() if torch.is_tensor(eta_hat) else eta_hat,
                     np.float64).copy()
    S = eta.size
    if S == 1:
        return eta, np.zeros((1, 1))
    post = post if post is not None else LogitPosterior(cf, alpha)
    Q = _sum_zero_basis(S)
    eta -= eta.mean()
    f, g, H = post.value_grad_hess(eta)
    for _ in range(max_iter):
        gr, Hr = Q.T @ g, Q.T @ H @ Q
        w, U = np.linalg.eigh(Hr)
        shift = max(0.0, -w.min()) * 1.01 + 1e-12 * max(abs(w).max(), 1.0)
        step = Q @ (U @ ((U.T @ gr) / (w + shift)))
        dec = float(gr @ (U @ ((U.T @ gr) / (w + shift))))     # Newton decrement^2
        if dec < 1e-14 * max(1.0, abs(f)):
            break
        t = 1.0
        while t > 1e-12:
            new = eta - t * step
            fn = post.value_grad_hess(new, hess=False)[0]
            if np.isfinite(fn) and fn <= f - 1e-4 * t * dec:
                break
            t *= 0.5
        else:
            break                                               # no descent: stay put
        eta = new
        f, g, H = post.value_grad_hess(eta)
    return eta, _restricted_inverse(H, Q, tol_rel)


def compute_logit_covariance(eta_hat, cf, alpha, tol_rel: float = 1e-10):
    """Laplace covariance of the logits eta [|S|, |S|] (float64, a tensor), in the softmax
    basis, at the mode of the logit density (see `laplace_logits`)."""
    return torch.from_numpy(laplace_logits(eta_hat, cf, alpha, tol_rel)[1])


def compute_posterior_covariance(eta_hat, cf, alpha, tol_rel: float = 1e-10, cov_eta=None):
    """Sigma_pi = J Cov(eta) J^T: delta-method covariance of the weights pi [|S|, |S|]
    (float32), from the softmax-basis Laplace approximation, J the softmax Jacobian.
    Without `cov_eta` the approximation is computed here and J is taken at its mode;
    with `cov_eta`, J is taken at `eta_hat` (pass the mode the covariance belongs to)."""
    if cov_eta is None:
        eta_hat, cov_eta = laplace_logits(eta_hat, cf, alpha, tol_rel)
    eta = torch.as_tensor(np.asarray(eta_hat.detach().double() if torch.is_tensor(eta_hat)
                                     else eta_hat, np.float64))
    cov_eta = torch.as_tensor(np.asarray(cov_eta, np.float64))
    pi = torch.softmax(eta, dim=0)
    J = torch.diag(pi) - torch.outer(pi, pi)
    Sigma_pi = J @ cov_eta @ J.T
    return (0.5 * (Sigma_pi + Sigma_pi.T)).float()


def sample_weights(eta_hat, cov_eta, n_draws=2000, seed=0, post: "LogitPosterior" = None,
                   oversample: int = 4, return_ess: bool = False):
    """Draws of the weights pi [n_draws, |S|] (float32): eta ~ N(eta_hat, Cov(eta)) on the
    sum-zero subspace, mapped through the softmax (the Laplace approximation).

    With `post` (a `LogitPosterior`) the Gaussian draws are an importance proposal:
    oversample * n_draws of them are weighted by p(eta) / N(eta) and n_draws are
    resampled, which removes the Laplace approximation's shape error. return_ess=True
    also returns the effective sample size of the importance weights (None without
    `post`).
    """
    eta = np.asarray(eta_hat.detach().double() if torch.is_tensor(eta_hat) else eta_hat, float)
    cov = np.asarray(cov_eta.double() if torch.is_tensor(cov_eta) else cov_eta, float)
    S = eta.size
    Q = _sum_zero_basis(S) if S > 1 else np.zeros((1, 0))
    w, V = np.linalg.eigh(0.5 * (Q.T @ cov @ Q + (Q.T @ cov @ Q).T)) if S > 1 else (
        np.zeros(0), np.zeros((0, 0)))
    L = Q @ (V * np.sqrt(np.clip(w, 0.0, None)))          # [S, S-1]
    rng = np.random.default_rng(seed)
    # with one subset the weight is 1 with certainty: there is nothing to reweight
    reweight = post is not None and S > 1
    n_prop = n_draws * (oversample if reweight else 1)
    Z = rng.standard_normal((n_prop, L.shape[1]))
    E = eta[None, :] + Z @ L.T
    ess = None
    if reweight:
        lw = np.concatenate([post.log_density(E[a:a + 256]) for a in range(0, n_prop, 256)])
        lw = lw + 0.5 * (Z ** 2).sum(axis=1)               # minus log N(eta), up to a constant
        lw -= lw.max()
        p = np.exp(lw); p /= p.sum()
        ess = float(1.0 / np.sum(p ** 2))
        E = E[rng.choice(n_prop, size=n_draws, replace=True, p=p)]
    E = E - E.max(axis=1, keepdims=True)
    P = np.exp(E)
    P = (P / P.sum(axis=1, keepdims=True)).astype(np.float32)
    return (P, ess) if return_ess else P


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
