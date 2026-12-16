"""
SubsetMixturePredictor: exact inference for the mixture-of-Student-t predictor.

Given a fitted SubsetMaker (cells refit on full training data) and a learned
weight vector pi, this exposes:
  * predict             -- predictive mean (convex combination of component means),
  * predictive_variance -- the mixture variance A + B + C, with the fitted-mean
                           sensitivity D to weight uncertainty reported separately,
  * nll                 -- exact mixture log score,
  * crps                -- mixture CRPS by numerical integration of the exact CDF,
  * cdf / pit           -- mixture CDF and probability-integral-transform values,
  * interval            -- exact central intervals via bisection on the mixture CDF
                           (optionally inflated by Laplace weight uncertainty),
  * calibration         -- empirical coverage of the exact intervals,
  * explain / explain_order -- per-subset / per-order local contributions.

Rows whose feature combination matches no training cell under any subset fall
back to the global prior-predictive component (rather than predicting 0).
"""

import numpy as np
import pandas as pd
import torch

from . import cells as _cells
from .scoring import crps_standardized


class SubsetMixturePredictor:
    def __init__(self, subset_maker, weight_vector):
        self.subset_maker = subset_maker
        w = weight_vector.detach() if torch.is_tensor(weight_vector) else torch.as_tensor(weight_vector)
        self.weight_vector = w.float()
        self.subsets = subset_maker.subsets

    # ------------------------------------------------------------------ #
    def _components(self, df):
        """Per-example mixture arrays (numpy [B, |S|]); handles the empty-support
        fallback so no row ever gets an all-zero mixture."""
        X = torch.tensor(df[self.subset_maker.subset_features].to_numpy())
        c = self.subset_maker.batch_components(X)
        loc = c["loc"].numpy().copy(); scale2 = c["scale2"].numpy().copy()
        dfree = c["df"].numpy().copy(); e_sigma2 = c["e_sigma2"].numpy().copy()
        var_mu = c["var_mu"].numpy().copy(); n = c["n"].numpy(); mask = c["mask"].numpy()

        piw = self.weight_vector.numpy()[None, :] * mask
        valid_mass = piw.sum(axis=1)                       # Z before renormalization
        Z = np.where(valid_mass > 0, valid_mass, 1.0)[:, None]
        tilde = piw / Z

        # no cell with positive weight matched (no cell at all, or only cells whose weight
        # is zero, as in a single-subset benchmark): use the prior predictive
        none_valid = ~(valid_mass > 0)
        if none_valid.any():
            fb = self.subset_maker._fallback
            loc[none_valid, :] = float(fb["loc"][0])
            scale2[none_valid, :] = float(fb["scale2"][0])
            dfree[none_valid, :] = float(fb["df"][0])
            e_sigma2[none_valid, :] = float(fb["e_sigma2"][0])
            var_mu[none_valid, :] = float(fb["var_mu"][0])
            tilde[none_valid, :] = 1.0 / tilde.shape[1]    # uniform over identical fallback comps
        return dict(tilde=tilde, loc=loc, scale2=scale2, df=dfree, e_sigma2=e_sigma2,
                    var_mu=var_mu, mask=mask, n=n, none_valid=none_valid, valid_mass=valid_mass)

    # ------------------------------------------------------------------ #
    def predict(self, df, return_debug: bool = False):
        c = self._components(df)
        mean = (c["tilde"] * c["loc"]).sum(axis=1)
        return (mean, c) if return_debug else mean

    def _variance(self, c, sigma_pi=None):
        """Variance of the fitted mixture, total = A + B + C:
            A = sum_s w_s E[sigma^2]          within-cell noise
            B = sum_s w_s Var(mu)             cell-estimation
            C = sum_s w_s (m_s - m)^2         between-component disagreement
        A + B = sum_s w_s v_s is the mixed component variance, so total is exactly the
        variance of the mixture that NLL, CDF, intervals and CRPS use.

        D (only with `sigma_pi`) is the delta-method variance of the fitted MEAN under
        Laplace uncertainty in the weights -- a sensitivity of m, reported separately.
        It is NOT part of the predictive variance: integrating over the weights with
        the component distributions fixed gives the mixture at the mean weights, whose
        disagreement term C already contains Var_w(m); adding D would count it twice.
        """
        mean = (c["tilde"] * c["loc"]).sum(axis=1)
        A = (c["tilde"] * c["e_sigma2"]).sum(axis=1)                    # within-cell noise
        B = (c["tilde"] * c["var_mu"]).sum(axis=1)                      # cell-estimation
        C = (c["tilde"] * (c["loc"] - mean[:, None]) ** 2).sum(axis=1)  # disagreement
        D = np.zeros_like(A)
        if sigma_pi is not None:
            Sig = sigma_pi.numpy() if torch.is_tensor(sigma_pi) else np.asarray(sigma_pi)
            Zsum = (self.weight_vector.numpy()[None, :] * c["mask"]).sum(axis=1, keepdims=True)
            Zsum = np.where(Zsum > 0, Zsum, 1.0)
            g = c["mask"] * (c["loc"] - mean[:, None]) / Zsum          # d yhat / d pi_s
            D = np.clip(np.einsum("bs,st,bt->b", g, Sig, g), 0.0, None)
        return dict(mean=mean, A=A, B=B, C=C, D=D, total=A + B + C)

    def predictive_variance(self, df, sigma_pi=None, return_components: bool = False):
        v = self._variance(self._components(df), sigma_pi)
        return v if return_components else v["total"]

    # ------------------------------------------------------------------ #
    def _mix_logpdf(self, c, y):
        lp = _cells.student_t_logpdf_np(y[:, None], c["loc"], c["scale2"], c["df"])
        w = c["tilde"].astype(np.float64)          # float32 floor 1e-300 -> 0; use float64
        logw = np.full(w.shape, -np.inf)
        np.log(w, where=w > 0, out=logw)           # log only where w>0 (no log(0) warning)
        m = np.max(logw + lp, axis=1, keepdims=True)
        return m[:, 0] + np.log(np.exp(logw + lp - m).sum(axis=1))

    def _mix_cdf(self, c, grid):
        """Mixture CDF on a per-example grid [B, G]; returns [B, G]."""
        F = np.zeros_like(grid, dtype=float)
        for s in range(c["loc"].shape[1]):
            w = c["tilde"][:, s][:, None]
            F += w * _cells.student_t_cdf_np(
                grid, c["loc"][:, s][:, None], c["scale2"][:, s][:, None], c["df"][:, s][:, None])
        return F

    def nll(self, df, y):
        """Mean negative log-likelihood under the exact Student-t mixture."""
        return float(-self._mix_logpdf(self._components(df), np.asarray(y, float)).mean())

    def cdf(self, df, y):
        """Mixture CDF F(y | x) per row (used for PIT / calibration)."""
        c = self._components(df)
        return self._mix_cdf(c, np.asarray(y, float)[:, None])[:, 0]

    def pit(self, df, y):
        """Probability-integral-transform values F(y_i | x_i); uniform if calibrated."""
        return self.cdf(df, y)

    def crps(self, df, y, grid_size: int = 512, span: float = 10.0):
        """Mean CRPS of the exact mixture, by numerical integration of its CDF.

        The Student-t mixture has no closed-form CRPS, so the integral of
        (F(t) - 1{t >= y})^2 is computed numerically, on the standardized scale
        z = (t - mean) / sd (`smm.scoring.crps_on_grid`): the trapezoid rule on
        `grid_size` points over [-span, span], with the grid cell that holds y split at
        y, and Gauss-Legendre rules for the tails beyond the grid and for an outcome
        outside it. The trapezoid rule's leading error, h^2/6 times the predictive density
        at y (Euler-Maclaurin, from the kink of the integrand at y), is subtracted. Against
        closed forms and adaptive quadrature the relative error is below 5e-5 at any
        outcome for Student-t components with 2.5 or more degrees of freedom and for
        bimodal mixtures, and below 1e-5 for a Gaussian (tests/test_package_review.py).
        """
        y = np.asarray(y, float)
        c = self._components(df)
        v = self._variance(c)
        std = np.sqrt(np.maximum(v["total"], 1e-12))
        keys = ("tilde", "loc", "scale2", "df")

        def cdf(t, rows):
            return self._mix_cdf({k: c[k][rows] for k in keys}, t)

        per_row = crps_standardized(cdf, y, v["mean"], std, np.exp(self._mix_logpdf(c, y)),
                                    grid_size=grid_size, span=span)
        return float(per_row.mean())

    # ------------------------------------------------------------------ #
    def _interval_from_c(self, c, level, span, sigma_pi, include_weight_uncertainty):
        v = self._variance(c, sigma_pi if include_weight_uncertainty else None)
        mean, std = v["mean"], np.sqrt(np.maximum(v["total"], 1e-12))
        lo_q, hi_q = (1 - level) / 2, 1 - (1 - level) / 2
        a, b = mean - span * std, mean + span * std
        lo = self._quantile(c, lo_q, a.copy(), b.copy())
        hi = self._quantile(c, hi_q, a.copy(), b.copy())
        if include_weight_uncertainty and sigma_pi is not None:
            base = np.maximum(v["total"], 1e-12)              # A+B+C (exact-mixture var)
            factor = np.sqrt((base + v["D"]) / base)
            lo = mean - (mean - lo) * factor                  # conservative widening by D
            hi = mean + (hi - mean) * factor
        return lo, hi

    def interval(self, df, level: float = 0.95, grid_size: int = 512, span: float = 12.0,
                 sigma_pi=None, include_weight_uncertainty: bool = False):
        """
        Exact central `level` interval via bisection on the mixture CDF.

        By default the interval is the exact interval of the fitted mixture (variance
        A + B + C). include_weight_uncertainty=True (with `sigma_pi`) widens it by the
        fitted-mean sensitivity D via variance-matched scaling. That is a conservative
        sensitivity band, not the interval of a predictive distribution (see
        `_variance`: integrating over the weights does not add D).
        """
        c = self._components(df)
        return self._interval_from_c(c, level, span, sigma_pi, include_weight_uncertainty)

    def _quantile(self, c, q, a, b, iters: int = 60):
        for _ in range(iters):
            mid = 0.5 * (a + b)
            F = self._mix_cdf(c, mid[:, None])[:, 0]
            hi = F > q
            b = np.where(hi, mid, b)
            a = np.where(hi, a, mid)
        return 0.5 * (a + b)

    def calibration(self, df, y, levels=None, sigma_pi=None, include_weight_uncertainty=False):
        """Empirical coverage of the exact mixture intervals at each nominal level."""
        if levels is None:
            levels = [0.5, 0.8, 0.9, 0.95, 0.99]
        y = np.asarray(y, float)
        c = self._components(df)
        rows = []
        for lv in levels:
            lo, hi = self._interval_from_c(c, lv, 12.0, sigma_pi, include_weight_uncertainty)
            rows.append(dict(nominal=lv, empirical=float(((y >= lo) & (y <= hi)).mean())))
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    def explain(self, row_df, centered: bool = False, baseline=None):
        """
        Per-subset local contributions for one row. If centered, contributions are
        tilde_pi_s * (cell_mean - baseline) and sum to prediction - baseline
        (baseline defaults to the global mean m0), which is easier to read.
        """
        c = self._components(row_df)
        tilde, loc = c["tilde"][0], c["loc"][0]
        row_vals = row_df.iloc[0]
        mu0 = float(self.subset_maker.prior.m0) if baseline is None else float(baseline)
        if c["none_valid"][0]:
            # No training cell matches this input: the forecast is the global
            # prior predictive, reported as one order-0 "subset" with weight 1.
            fb = float(self.subset_maker._fallback["loc"][0])
            out = pd.DataFrame([dict(subset=(), order=0, cell=(), cell_mean=fb, lift=fb - mu0,
                                     masked_weight=1.0,
                                     contribution=(fb - mu0) if centered else fb)])
            out.attrs["baseline"] = mu0
            out.attrs["predicted_mean"] = fb
            return out
        rows = []
        for i, s in enumerate(self.subsets):
            if not c["mask"][0, i]:
                continue
            contrib = tilde[i] * (loc[i] - mu0) if centered else tilde[i] * loc[i]
            rows.append(dict(subset=s, order=len(s),
                             cell=tuple(int(row_vals[f]) for f in s),
                             cell_mean=float(loc[i]), lift=float(loc[i] - mu0),
                             masked_weight=float(tilde[i]), contribution=float(contrib)))
        out = pd.DataFrame(rows).sort_values("contribution", key=np.abs, ascending=False)
        out.attrs["baseline"] = mu0
        out.attrs["predicted_mean"] = float((tilde * loc).sum())
        return out.reset_index(drop=True)

    def explain_order(self, row_df, centered: bool = True):
        """Local contributions aggregated by interaction order k (easier to read)."""
        e = self.explain(row_df, centered=centered)
        g = e.groupby("order")["contribution"].sum().reset_index()
        g.attrs["baseline"] = e.attrs["baseline"]
        g.attrs["predicted_mean"] = e.attrs["predicted_mean"]
        return g
