"""A scikit-learn-style regressor over the package's subset mixtures.

`SubsetMixtureRegressor` follows scikit-learn's estimator conventions without
depending on scikit-learn: constructor arguments are stored unchanged and checked
in `fit`, `fit(X, y)` returns the estimator, fitted attributes end in an
underscore, and `get_params` / `set_params` let `clone`, `Pipeline`,
`GridSearchCV` and `cross_val_score` treat it like any scikit-learn regressor.

It wraps the estimators of this package:

    cells="student", pooling="parents"  H-SMM   (smm.HRSMM, or smm.scalable.StudentHSMM)
    cells="student", pooling="global"   SMM-global (cells pooled toward the root)
    cells="kernel",  pooling="parents"  H-SMM-K (smm.scalable.KernelHSMM = KernelSMM)
    cells="kernel",  pooling="global"   SMM-K

Every column of X is treated as categorical: each distinct value is a level, and
levels not seen in `fit` simply match no cell. Bin continuous features first.
"""

import functools
import inspect
import math
import numbers
import warnings

import numpy as np
import pandas as pd
from scipy.stats import norm, t as student_t

from . import cells as C
from .hierarchy import HierarchicalCellConfig
from .hr_smm import HRSMM
from .provenance import contribution_table, observation_weights

__all__ = ["SubsetMixtureRegressor", "predictive_scorer", "NotFittedError"]

_TARGET = "__smm_target__"
_AUTO_LATTICE_MAX = 1023        # engine="auto": larger dictionaries use the pattern engine
_PATTERN_MAX_FEATURES = 15
_LATTICE_MAX_SUBSETS = 32767


class NotFittedError(ValueError, AttributeError):
    """A prediction method was called before `fit`. Like scikit-learn's exception of
    the same name (from which it also derives when scikit-learn is installed), it is
    both a ValueError and an AttributeError."""


class SubsetMixtureRegressor:
    """Probabilistic regression on categorical features by a subset mixture.

    For every subset of the features, the training rows that share the query's
    values on that subset form a cell; each cell has a predictive distribution,
    pooled toward the cells one feature coarser ("parents") or toward the overall
    distribution ("global"); a mixture over subsets, with weights fitted by a
    cross-fitted log score, combines the cells observed at the query.
    ``fit(X, y)`` holds out `validation_fraction` of the rows to choose the order
    growth `order_gamma` (and, for kernel cells, the bandwidth) and to stop the
    weight optimization.

    Parameters
    ----------
    cells : {"student", "kernel"}, default "student"
        Cell distribution: conjugate Normal-Inverse-Gamma -> Student-t, or a kernel
        density of the cell's training responses.
    pooling : {"parents", "global"}, default "parents"
        Pool each cell toward its drop-one parents (hierarchical) or toward the root.
    order_gamma : float or sequence of float, default (0.0, 0.5, 1.0)
        Pooling strength grows with order k as kappa0 * exp(gamma * (k - 1)). With
        several values, the one with the best validation score is kept.
    kappa0 : float, default 1.0
        Prior pseudo-count of order-one cells.
    a0 : float, default 2.0
        Normal-Inverse-Gamma shape (> 1).
    alpha0 : float, default 0.1
        Dirichlet prior on the mixture weights: exponents 1 + alpha0 * exp(-lam * k).
    lam : float, default 0.0
        Order tilt of the Dirichlet prior (Student-t cells only).
    max_order : int or None, default None
        Largest subset size (Student-t cells, lattice engine). None uses every subset.
    bandwidths : sequence of float, default (0.05, ..., 3.0)
        Kernel cells: candidate multiples of the rule-of-thumb bandwidth.
    bandwidth_rule : {"paired", "1se", "min"}, default "paired"
        Kernel cells: how the bandwidth is chosen from validation CRPS.
    engine : {"auto", "lattice", "pattern"}, default "auto"
        "lattice" builds every subset's cells (smm.HRSMM: supports `max_order` and
        provenance for Student-t cells); "pattern" computes the same fit from
        per-query sums (smm.scalable: many rows, up to 15 features). "auto" uses
        the lattice for at most 1023 subsets and Student-t cells, else the pattern
        engine. Kernel cells always use the pattern engine.
    n_folds : int, default 5
        Cross-fitting folds for the weight fit.
    epochs, learning_rate, patience : int, float, int
        Adam optimization of the mixture weights, early-stopped on validation.
    validation_fraction : float, default 0.2
        Share of rows held out when `fit` gets no `X_val`.
    random_state : int or None, default 0
        Seeds the split, folds and optimizer. None draws a new seed per fit.

    Attributes
    ----------
    model_ : the fitted package estimator (HRSMM, StudentHSMM or KernelHSMM).
    engine_ : {"lattice", "pattern"}
    gamma_ : float, the selected order growth.
    bandwidth_ : float or None, the selected kernel bandwidth.
    selection_ : list of dict, validation scores of every candidate.
    subset_weights_ : pandas.Series, fitted mixture weight of every subset.
    n_features_in_ : int
    feature_names_in_ : ndarray, only when X had string column names.
    categories_ : list of pandas.Index, the levels of each feature seen in fit.

    Examples
    --------
    >>> model = SubsetMixtureRegressor().fit(X_train, y_train)      # doctest: +SKIP
    >>> mean, std = model.predict(X_test, return_std=True)          # doctest: +SKIP
    >>> lo, hi = model.predict_interval(X_test, level=0.9).T        # doctest: +SKIP
    """

    # scikit-learn before 1.6 reads the estimator type here.
    _estimator_type = "regressor"

    def __init__(self, *, cells="student", pooling="parents", order_gamma=(0.0, 0.5, 1.0),
                 kappa0=1.0, a0=2.0, alpha0=0.1, lam=0.0, max_order=None,
                 bandwidths=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0),
                 bandwidth_rule="paired", engine="auto", n_folds=5, epochs=400,
                 learning_rate=0.05, patience=40, validation_fraction=0.2, random_state=0):
        # Stored unchanged, as scikit-learn's clone requires; checked in fit.
        self.cells = cells
        self.pooling = pooling
        self.order_gamma = order_gamma
        self.kappa0 = kappa0
        self.a0 = a0
        self.alpha0 = alpha0
        self.lam = lam
        self.max_order = max_order
        self.bandwidths = bandwidths
        self.bandwidth_rule = bandwidth_rule
        self.engine = engine
        self.n_folds = n_folds
        self.epochs = epochs
        self.learning_rate = learning_rate
        self.patience = patience
        self.validation_fraction = validation_fraction
        self.random_state = random_state

    # -- scikit-learn estimator protocol --------------------------------------
    @classmethod
    def _parameter_names(cls):
        return [p for p in inspect.signature(cls.__init__).parameters if p != "self"]

    def get_params(self, deep=True):
        """Constructor parameters by name; `deep` is accepted for compatibility."""
        return {name: getattr(self, name) for name in self._parameter_names()}

    def set_params(self, **params):
        """Set constructor parameters by name and return the estimator."""
        valid = self._parameter_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(f"Invalid parameter {name!r} for {type(self).__name__}; "
                                 f"valid parameters are {valid}.")
            setattr(self, name, value)
        return self

    def __repr__(self):
        defaults = inspect.signature(type(self).__init__).parameters
        changed = [f"{k}={v!r}" for k, v in self.get_params().items()
                   if _differs(v, defaults[k].default)]
        return f"{type(self).__name__}({', '.join(changed)})"

    def __sklearn_is_fitted__(self):
        return hasattr(self, "model_")

    def __sklearn_tags__(self):
        """Estimator tags for scikit-learn 1.6 and later."""
        from sklearn.utils import InputTags, RegressorTags, Tags, TargetTags
        # poor_score: scikit-learn's generic checks fit continuous features, which a
        # categorical model treats as all-distinct levels.
        return Tags(estimator_type="regressor", target_tags=TargetTags(required=True),
                    regressor_tags=RegressorTags(poor_score=True),
                    input_tags=InputTags(categorical=True))

    def _more_tags(self):          # scikit-learn < 1.6
        return {"poor_score": True, "requires_y": True}

    # -- fitting ----------------------------------------------------------------
    def fit(self, X, y, *, X_val=None, y_val=None):
        """Fit the model and return the estimator.

        X : array-like or DataFrame of shape (n_rows, n_features), categorical values
            (strings, integers, booleans or other hashable scalars; no missing values).
        y : array-like of shape (n_rows,), numeric.
        X_val, y_val : optional explicit validation rows; then every row of X trains
            the cells and `validation_fraction` is ignored.
        """
        name = type(self).__name__
        if y is None:
            raise ValueError(f"{name} requires y to be passed, but the target y is None.")
        if (X_val is None) != (y_val is None):
            raise ValueError("Pass X_val and y_val together.")
        opts = self._checked_params()
        frame, names = _as_frame(X, "X")
        yv = _target(y, len(frame))
        n, D = frame.shape
        if X_val is None:
            frac = self.validation_fraction
            if not (isinstance(frac, numbers.Real) and 0 < frac < 1):
                raise ValueError(f"validation_fraction must be in (0, 1); got {frac!r}.")
            n_val = max(1, int(round(frac * n)))
            if n - n_val < opts["n_folds"]:
                raise ValueError(f"{name} needs at least {opts['n_folds'] + 1} rows "
                                 f"(n_folds={opts['n_folds']} plus validation); got n_samples={n}.")
            perm = np.random.default_rng(opts["seed"]).permutation(n)
            va_idx, tr_idx = np.sort(perm[:n_val]), np.sort(perm[n_val:])
            fit_frame = frame
            tr_rows, va_rows = tr_idx, va_idx
            y_tr, y_va = yv[tr_idx], yv[va_idx]
        else:
            fv, names_v = _as_frame(X_val, "X_val")
            if fv.shape[1] != D:
                raise ValueError(f"X_val has {fv.shape[1]} features, but X has {D}.")
            if names is not None and names_v is not None and not np.array_equal(names, names_v):
                raise ValueError("X_val must have the same feature names as X.")
            y_va = _target(y_val, len(fv))
            if n < opts["n_folds"]:
                raise ValueError(f"{name} needs at least n_folds={opts['n_folds']} training "
                                 f"rows; got n_samples={n}.")
            fit_frame = pd.concat([frame, fv], ignore_index=True)
            tr_rows, va_rows = np.arange(n), np.arange(n, n + len(fv))
            y_tr = yv
        if opts["cells"] == "kernel" and np.ptp(y_tr) == 0:
            raise ValueError("Kernel cells need a non-constant y.")

        feats = (list(names) if names is not None and _TARGET not in names
                 else [f"x{j}" for j in range(D)])
        self.categories_ = [pd.Index(pd.unique(fit_frame[j])) for j in range(D)]
        _warn_high_cardinality(fit_frame, feats, self.categories_)
        codes = self._codes(fit_frame, feats)
        tr = codes.iloc[tr_rows].reset_index(drop=True); tr[_TARGET] = y_tr
        va = codes.iloc[va_rows].reset_index(drop=True); va[_TARGET] = y_va

        self.n_features_in_ = D
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.features_ = feats
        self.engine_ = engine = self._resolve_engine(D, opts)
        if opts["cells"] == "kernel":
            self._fit_kernel(tr, va, feats, opts)
        elif engine == "lattice":
            self._fit_student_lattice(tr, va, feats, opts)
        else:
            self._fit_student_pattern(tr, va, feats, opts)
        return self

    def _checked_params(self):
        def choice(name, allowed):
            v = getattr(self, name)
            if v not in allowed:
                raise ValueError(f"{name} must be one of {allowed}; got {v!r}.")
            return v
        cells = choice("cells", ("student", "kernel"))
        choice("pooling", ("parents", "global"))
        choice("engine", ("auto", "lattice", "pattern"))
        choice("bandwidth_rule", ("paired", "1se", "min"))
        g = self.order_gamma
        gammas = (float(g),) if isinstance(g, numbers.Real) else tuple(float(v) for v in g)
        if not gammas:
            raise ValueError("order_gamma must give at least one value.")
        bws = tuple(float(v) for v in self.bandwidths)
        if not bws or min(bws) <= 0:
            raise ValueError("bandwidths must be positive multiples.")
        if not (self.kappa0 > 0):
            raise ValueError(f"kappa0 must be positive; got {self.kappa0!r}.")
        if not (self.a0 > 1):
            raise ValueError(f"a0 must exceed 1; got {self.a0!r}.")
        if self.alpha0 < 0:
            raise ValueError(f"alpha0 must be nonnegative; got {self.alpha0!r}.")
        if not (isinstance(self.n_folds, numbers.Integral) and self.n_folds >= 2):
            raise ValueError(f"n_folds must be an integer >= 2; got {self.n_folds!r}.")
        if self.max_order is not None and not (isinstance(self.max_order, numbers.Integral)
                                               and self.max_order >= 1):
            raise ValueError(f"max_order must be None or a positive integer; got {self.max_order!r}.")
        if cells == "kernel" and self.lam != 0:
            raise ValueError("lam (the order tilt of the weight prior) applies to Student-t "
                             "cells only.")
        rs = self.random_state
        if rs is None:
            seed = int(np.random.SeedSequence().entropy % (2 ** 31))
        elif isinstance(rs, numbers.Integral):
            seed = int(rs)
        else:
            raise ValueError(f"random_state must be an int or None; got {rs!r}.")
        return dict(cells=cells, gammas=gammas, bandwidths=bws, seed=seed,
                    n_folds=int(self.n_folds), pool=self.pooling == "parents")

    def _resolve_engine(self, D, opts):
        k = self.max_order if self.max_order is not None else D
        n_sub = sum(math.comb(D, j) for j in range(1, min(k, D) + 1))
        engine = self.engine
        if opts["cells"] == "kernel":
            if engine == "lattice":
                raise ValueError("Kernel cells use the pattern engine (it reproduces "
                                 "smm.kernel_smm.KernelSMM exactly); use engine='auto'.")
            engine = "pattern"
        elif engine == "auto":
            engine = "lattice" if (self.max_order is not None or n_sub <= _AUTO_LATTICE_MAX) \
                else "pattern"
        if engine == "pattern":
            if self.max_order is not None:
                raise ValueError("max_order needs engine='lattice' (the pattern engine uses "
                                 "every subset).")
            if D > _PATTERN_MAX_FEATURES:
                raise ValueError(f"The pattern engine handles at most {_PATTERN_MAX_FEATURES} "
                                 f"features; got {D}. Set max_order to use the lattice engine.")
        elif n_sub > _LATTICE_MAX_SUBSETS:
            raise ValueError(f"{n_sub} subsets is too many for the lattice engine; set "
                             "max_order or use engine='pattern' (at most 15 features).")
        return engine

    def _fit_student_lattice(self, tr, va, feats, opts):
        yva = va[_TARGET].to_numpy(float)
        best, self.selection_ = None, []
        for g in opts["gammas"]:
            hier = HierarchicalCellConfig(order_gamma=g, kappa0=float(self.kappa0),
                                          a0=float(self.a0), pool_location=opts["pool"],
                                          pool_scale=opts["pool"])
            m = HRSMM(feats, _TARGET, hierarchy=hier, kappa0=float(self.kappa0),
                      a0=float(self.a0), alpha0=float(self.alpha0), lam=float(self.lam),
                      cross_fit=True, K=opts["n_folds"], max_order=self.max_order,
                      epochs=int(self.epochs), lr=float(self.learning_rate),
                      patience=int(self.patience), laplace=False,
                      seed=opts["seed"]).fit(tr, va)
            v = m.nll(va, yva)
            self.selection_.append(dict(gamma=g, val_nll=float(v)))
            if best is None or v < best[0]:
                best = (v, g, m)
        _, self.gamma_, self.model_ = best
        self.bandwidth_ = None

    def _fit_student_pattern(self, tr, va, feats, opts):
        from .scalable import StudentHSMM
        m = StudentHSMM(feats, _TARGET, gammas=opts["gammas"], pool_location=opts["pool"],
                        pool_scale=opts["pool"], kappa0=float(self.kappa0), a0=float(self.a0),
                        alpha0=float(self.alpha0), lam=float(self.lam), K=opts["n_folds"],
                        epochs=int(self.epochs), lr=float(self.learning_rate),
                        patience=int(self.patience), seed=opts["seed"]).fit(tr, va)
        self.model_, self.gamma_, self.bandwidth_ = m, m.gamma_, None
        self.selection_ = list(m.selection_)

    def _fit_kernel(self, tr, va, feats, opts):
        from .scalable import KernelHSMM
        m = KernelHSMM(feats, _TARGET, hierarchical=opts["pool"], h_mult=opts["bandwidths"],
                       gammas=opts["gammas"], kappa1=float(self.kappa0), a0=float(self.a0),
                       K=opts["n_folds"], alpha=1.0 + float(self.alpha0),
                       lr=float(self.learning_rate), epochs=int(self.epochs),
                       patience=int(self.patience), seed=opts["seed"],
                       select=self.bandwidth_rule).fit(tr, va)
        self.model_, self.gamma_, self.bandwidth_ = m, m.gamma_, m.h_
        self.selection_ = list(m.selection_)

    # -- input handling ---------------------------------------------------------
    def _codes(self, frame, feats):
        return pd.DataFrame({f: self.categories_[j].get_indexer(frame[j]).astype(np.int64)
                             for j, f in enumerate(feats)})

    def _validated(self, X):
        if not hasattr(self, "model_"):
            raise _not_fitted_error_type()(
                f"This {type(self).__name__} instance is not fitted yet. Call 'fit' with "
                "appropriate arguments before using this estimator.")
        names = _feature_names(X)
        fitted = getattr(self, "feature_names_in_", None)
        name = type(self).__name__
        if fitted is None and names is not None:
            warnings.warn(f"X has feature names, but {name} was fitted without feature names",
                          UserWarning, stacklevel=3)
        elif fitted is not None and names is None:
            warnings.warn(f"X does not have valid feature names, but {name} was fitted with "
                          "feature names", UserWarning, stacklevel=3)
        elif fitted is not None and not np.array_equal(names, fitted):
            raise ValueError("The feature names should match those that were passed during "
                             f"fit.\nExpected {list(fitted)}, got {list(names)}.")
        frame, _ = _as_frame(X, "X")
        if frame.shape[1] != self.n_features_in_:
            raise ValueError(f"X has {frame.shape[1]} features, but {name} is expecting "
                             f"{self.n_features_in_} features as input.")
        return self._codes(frame, self.features_)

    def _mixtures(self, X=None, coded=None):
        """(row slice, predictive mixture) blocks for the rows of X (or of `coded`)."""
        if coded is None:
            coded = self._validated(X)
        m, model = len(coded), self.model_
        if self.cells == "kernel":
            root = model.root_params()
            bs = max(1, int(5e6 // max(1, model.n_)))
            for a in range(0, m, bs):
                sl = slice(a, min(m, a + bs))
                A, r = model.observation_weights(coded.iloc[sl])
                yield sl, _KernelMixture(A, r, model.ytr_, model.h_, root)
            return
        for a in range(0, m, 4096):
            sl = slice(a, min(m, a + 4096))
            block = coded.iloc[sl]
            c = (model.predictor_._components(model._prep(block)) if self.engine_ == "lattice"
                 else model.components(block))
            yield sl, _StudentMixture(c)

    # -- prediction -------------------------------------------------------------
    def predict(self, X, return_std=False):
        """Predictive mean; with return_std=True also the predictive standard deviation."""
        means, stds = [], []
        for _, mix in self._mixtures(X):
            means.append(mix.mean); stds.append(np.sqrt(np.maximum(mix.var, 0.0)))
        mean = np.concatenate(means)
        return (mean, np.concatenate(stds)) if return_std else mean

    def predict_quantiles(self, X, quantiles=(0.05, 0.5, 0.95)):
        """Predictive quantiles, shape (n_rows, len(quantiles)), by bisection on the CDF."""
        qs = np.atleast_1d(np.asarray(quantiles, float))
        if np.any((qs <= 0) | (qs >= 1)):
            raise ValueError("quantiles must lie strictly between 0 and 1.")
        return np.concatenate([np.column_stack([_quantile(mix, q) for q in qs])
                               for _, mix in self._mixtures(X)])

    def predict_interval(self, X, level=0.95):
        """Central predictive interval, shape (n_rows, 2): ``lo, hi = ....T``."""
        if not (0 < level < 1):
            raise ValueError(f"level must lie strictly between 0 and 1; got {level!r}.")
        return self.predict_quantiles(X, ((1 - level) / 2, (1 + level) / 2))

    def sample(self, X, n_draws=1, random_state=None):
        """Draws from the predictive distribution of each row, shape (n_rows, n_draws).

        Exact draws from the fitted mixture: a cell is chosen with its mixture weight,
        then an outcome from that cell's Student-t (or, for kernel cells, a training
        response plus kernel noise, or the Student-t root). They are draws at the
        fitted weights, so they carry outcome noise and cell-estimation uncertainty
        but not uncertainty in the weights themselves.
        """
        if not (isinstance(n_draws, numbers.Integral) and n_draws >= 1):
            raise ValueError(f"n_draws must be a positive integer; got {n_draws!r}.")
        rng = np.random.default_rng(random_state)
        return np.concatenate([mix.sample(int(n_draws), rng) for _, mix in self._mixtures(X)])

    def predict_cdf(self, X, y):
        """Predictive distribution function F(y_i | x_i), one value per row."""
        return self._per_row(X, y, "cdf")

    def predict_logpdf(self, X, y):
        """Log predictive density log p(y_i | x_i), one value per row."""
        return self._per_row(X, y, "logpdf")

    def _per_row(self, X, y, what):
        coded = self._validated(X)
        yv = _target(y, None)
        if yv.size == 1:
            yv = np.full(len(coded), yv[0])
        elif len(yv) != len(coded):
            raise ValueError(f"Found input variables with inconsistent numbers of samples: "
                             f"[{len(coded)}, {len(yv)}]")
        return np.concatenate([getattr(mix, what)(yv[sl])
                               for sl, mix in self._mixtures(coded=coded)])

    def score(self, X, y):
        """Mean log predictive density of y; higher is better.

        A proper scoring rule, and the criterion the mixture weights are fitted by,
        so `GridSearchCV` and `cross_val_score` select by it. It is not R^2; pass
        ``scoring="r2"`` for that, or `predictive_scorer("crps")` for the CRPS.
        """
        return float(np.mean(self.predict_logpdf(X, y)))

    def crps(self, X, y):
        """Mean continuous ranked probability score of y (lower is better)."""
        coded = self._validated(X)
        df = coded.copy(); df[_TARGET] = _target(y, len(coded))
        if self.cells == "student" and self.engine_ == "lattice":
            return float(self.model_.crps(df, df[_TARGET].to_numpy(float)))
        return float(self.model_.score(df)[0]["CRPS"])

    # -- interpretation ----------------------------------------------------------
    def explain(self, X_row, group_by="shared_features", baseline=None):
        """Which training rows one forecast mean rests on.

        The predictive mean is an exact weighted average of the training outcomes.
        Returns their signed contributions A_i (y_i - baseline), grouped by the set of
        features each training row shares with the input (group_by=None: per row).
        They sum to the forecast minus `baseline` (default: the training mean); the
        table's attrs hold baseline, predicted_mean, root_mass and ess.
        """
        coded = self._validated(X_row)
        if len(coded) != 1:
            raise ValueError(f"explain takes one row; got {len(coded)}.")
        model = self.model_
        if self.cells == "kernel":
            A, r = model.observation_weights(coded)
            A, r = A[0], float(r[0])
            if model.root_params() is not None:      # the root's location is the mean of y
                A = A + r / model.n_
            Xtr = np.column_stack(model.pairs_.cols)
            xq = model._codes(coded)[0]
            info = dict(y=model.ytr_, match=Xtr == xq[None, :], features=self.features_,
                        predicted_mean=float(A @ model.ytr_), root_mass=r)
        elif self.engine_ == "lattice":
            A, info = observation_weights(model, coded)
        else:
            raise NotImplementedError("explain needs engine='lattice' for Student-t cells "
                                      "(or kernel cells).")
        return contribution_table(A, info, group_by=group_by, baseline=baseline)

    @property
    def subset_weights_(self):
        """Fitted mixture weight of every subset (a Series indexed by feature tuples)."""
        if not hasattr(self, "model_"):
            raise _not_fitted_error_type()(f"This {type(self).__name__} instance is not "
                                           "fitted yet.")
        m, feats = self.model_, self.features_
        if self.cells == "kernel":
            subs = [tuple(feats[d] for d in range(len(feats)) if mask >> d & 1)
                    for mask in m.cols_]
            w = np.asarray(m.pi_, float)
        elif self.engine_ == "lattice":
            subs, w = [tuple(s) for s in m.subsets_], m.weight_vector_.numpy().astype(float)
        else:
            subs, w = list(m.subsets_), np.asarray(m.pi_, float)
        return pd.Series(w, index=pd.Index(subs, tupleize_cols=False),
                         name="weight").sort_values(ascending=False)


# --------------------------------------------------------------------------- #
#  predictive mixtures for a block of rows
# --------------------------------------------------------------------------- #
class _StudentMixture:
    def __init__(self, c):
        self.w = np.asarray(c["tilde"], float)
        self.loc = np.asarray(c["loc"], float)
        self.scale2 = np.asarray(c["scale2"], float)
        self.df = np.asarray(c["df"], float)
        self.mean = (self.w * self.loc).sum(1)
        ev = np.asarray(c["e_sigma2"], float) + np.asarray(c["var_mu"], float)
        self.var = (self.w * ev).sum(1) + (self.w * (self.loc - self.mean[:, None]) ** 2).sum(1)

    def logpdf(self, y):
        lp = C.student_t_logpdf_np(y[:, None], self.loc, self.scale2, self.df)
        logw = np.full(self.w.shape, -np.inf)
        np.log(self.w, where=self.w > 0, out=logw)
        z = logw + lp
        mx = np.max(z, axis=1, keepdims=True)
        return mx[:, 0] + np.log(np.exp(z - mx).sum(1))

    def cdf(self, t):
        return (self.w * C.student_t_cdf_np(t[:, None], self.loc, self.scale2, self.df)).sum(1)

    def sample(self, k, rng):
        idx = _choose(self.w, k, rng)
        loc, s2, df = (np.take_along_axis(a, idx, axis=1) for a in (self.loc, self.scale2, self.df))
        z = np.where(df >= C.GAUSSIAN_DF, rng.standard_normal(df.shape),
                     rng.standard_t(np.minimum(df, C.GAUSSIAN_DF)))
        return loc + np.sqrt(s2) * z


class _KernelMixture:
    def __init__(self, A, r, ytr, h, root):
        self.A, self.r, self.ytr, self.h, self.root = A, np.asarray(r, float), ytr, h, root
        self.mean = A @ ytr
        m2 = A @ (ytr * ytr) + h * h * A.sum(1)
        if root is not None:
            loc, sc2, nu = root
            self.mean = self.mean + self.r * loc
            m2 = m2 + self.r * (sc2 * nu / (nu - 2.0) + loc * loc)
        self.var = m2 - self.mean ** 2

    def _root(self, fn, t):
        if self.root is None:
            return 0.0
        loc, sc2, nu = self.root
        return self.r * fn(t, nu, loc, math.sqrt(sc2))

    def logpdf(self, y):
        f = (self.A * norm.pdf((y[:, None] - self.ytr[None, :]) / self.h)).sum(1) / self.h
        f = f + self._root(student_t.pdf, y)
        return np.log(np.maximum(f, 1e-300))

    def cdf(self, t):
        F = (self.A * norm.cdf((t[:, None] - self.ytr[None, :]) / self.h)).sum(1)
        return F + self._root(student_t.cdf, t)

    def sample(self, k, rng):
        B = self.A.shape[0]
        out = self.ytr[_choose(self.A, k, rng)] + self.h * rng.standard_normal((B, k))
        if self.root is not None:
            loc, sc2, nu = self.root
            share = self.r / np.maximum(self.r + self.A.sum(1), 1e-300)
            use = rng.random((B, k)) < share[:, None]
            out = np.where(use, loc + math.sqrt(sc2) * rng.standard_t(nu, (B, k)), out)
        return out


def _choose(W, k, rng):
    """k indices per row, drawn with probabilities proportional to the row of W [B, S]:
    one searchsorted over the row-offset cumulative sums."""
    B, S = W.shape
    tot = W.sum(1, keepdims=True)
    cum = np.cumsum(W / np.where(tot > 0, tot, 1.0), axis=1)
    off = np.arange(B)[:, None]
    u = rng.random((B, k)) * cum[:, -1:]          # below each row's total: never past its
    pos = np.searchsorted((cum + off).ravel(), (u + off).ravel(),  # last positive weight
                          side="right").reshape(B, k)
    return np.clip(pos - off * S, 0, S - 1)


def _quantile(mix, q, iters=60):
    """Bisection for F(t) = q per row, after widening the bracket until it holds q."""
    sd = np.sqrt(np.maximum(mix.var, 1e-24))
    a, b = mix.mean - 12 * sd, mix.mean + 12 * sd
    for _ in range(30):
        low = mix.cdf(a) > q
        if not low.any():
            break
        a = np.where(low, a - 2 * (b - a), a)
    for _ in range(30):
        high = mix.cdf(b) < q
        if not high.any():
            break
        b = np.where(high, b + 2 * (b - a), b)
    for _ in range(iters):
        mid = 0.5 * (a + b)
        up = mix.cdf(mid) > q
        b = np.where(up, mid, b); a = np.where(up, a, mid)
    return 0.5 * (a + b)


# --------------------------------------------------------------------------- #
#  input validation
# --------------------------------------------------------------------------- #
def _feature_names(X):
    cols = getattr(X, "columns", None)
    if cols is None:
        return None
    cols = list(cols)
    is_str = [isinstance(c, str) for c in cols]
    if all(is_str) and cols:
        return np.asarray(cols, dtype=object)
    if any(is_str):
        raise TypeError("Feature names are only supported if all input features have string "
                        "names, but your input has mixed types of names; convert them all "
                        "to strings.")
    return None


def _as_frame(X, name):
    """X as a DataFrame with positional columns 0..D-1, checked; and its names."""
    if hasattr(X, "tocsr") or hasattr(X, "toarray") or type(X).__module__.startswith("scipy.sparse"):
        raise TypeError("Sparse input is not supported; pass a dense array or DataFrame.")
    names = _feature_names(X)
    if isinstance(X, pd.DataFrame):
        frame = X.copy()
        frame.columns = range(X.shape[1])
        frame = frame.reset_index(drop=True)
        shape = X.shape
    else:
        arr = np.asarray(X)
        if arr.ndim == 1:
            raise ValueError(f"Expected 2D array, got 1D array instead:\narray={arr}.\nReshape "
                             "your data either using array.reshape(-1, 1) if your data has a "
                             "single feature or array.reshape(1, -1) if it contains a single "
                             "sample.")
        if arr.ndim != 2:
            raise ValueError(f"Expected a 2D array for {name}; got {arr.ndim} dimensions.")
        shape = arr.shape
        frame = pd.DataFrame(arr) if shape[0] and shape[1] else None
    if shape[0] == 0:
        raise ValueError(f"Found array with 0 sample(s) (shape={shape}) while a minimum of 1 "
                         "is required.")
    if shape[1] == 0:
        raise ValueError(f"Found array with 0 feature(s) (shape={shape}) while a minimum of 1 "
                         "is required.")
    for j in range(shape[1]):
        col = frame[j]
        if col.dtype.kind == "c":
            raise ValueError("Complex data not supported.")
        if col.isna().any():
            raise ValueError(f"Input {name} contains NaN or missing values; impute them or "
                             "encode them as their own level.")
        if col.dtype.kind == "f" and not np.isfinite(col.to_numpy()).all():
            raise ValueError(f"Input {name} contains infinity.")
        if col.dtype.kind == "O":
            try:
                pd.unique(col)
            except TypeError:
                bad = next(v for v in col if not isinstance(v, (str, bytes, numbers.Number)))
                raise TypeError(f"Values of {name} must be hashable scalars (argument must be "
                                f"a string or a number, not '{type(bad).__name__}').") from None
            if any(isinstance(v, complex) for v in col):
                raise ValueError("Complex data not supported.")
            if any(isinstance(v, float) and not math.isfinite(v) for v in col):
                raise ValueError(f"Input {name} contains NaN or infinity.")
    return frame, names


def _target(y, n):
    """y as a finite float vector (a column vector is flattened with a warning)."""
    arr = np.asarray(y)
    if arr.ndim == 2 and arr.shape[1] == 1:
        warnings.warn("A column-vector y was passed when a 1d array was expected. Please "
                      "change the shape of y to (n_samples,), for example using ravel().",
                      _data_conversion_warning(), stacklevel=3)
        arr = arr.ravel()
    if arr.ndim == 0:
        arr = arr.reshape(1)
    if arr.ndim != 1:
        raise ValueError(f"y should be a 1d array, got an array of shape {arr.shape} instead.")
    if n is not None and len(arr) != n:
        raise ValueError(f"Found input variables with inconsistent numbers of samples: "
                         f"[{n}, {len(arr)}]")
    if arr.dtype.kind == "c":
        raise ValueError("Complex data not supported.")
    try:
        arr = arr.astype(float)
    except (TypeError, ValueError):
        raise ValueError("y must be numeric.") from None
    if not np.isfinite(arr).all():
        raise ValueError("Input y contains NaN or infinity.")
    return arr


def _warn_high_cardinality(frame, feats, cats):
    n = len(frame)
    for f, c in zip(feats, cats):
        if n >= 50 and len(c) > 0.5 * n:
            warnings.warn(f"Feature {f!r} has {len(c)} distinct values in {n} rows. Every "
                          "feature is treated as categorical, so a continuous feature should "
                          "be binned first.", UserWarning, stacklevel=3)


def _differs(value, default):
    try:
        return bool(value != default) if not isinstance(value, np.ndarray) else True
    except Exception:
        return value is not default


def _data_conversion_warning():
    try:
        from sklearn.exceptions import DataConversionWarning
    except ModuleNotFoundError:
        return UserWarning
    return DataConversionWarning


@functools.lru_cache(maxsize=None)
def _not_fitted_error_type():
    """NotFittedError, also deriving from scikit-learn's when it is installed."""
    try:
        from sklearn.exceptions import NotFittedError as SkNotFittedError
    except ModuleNotFoundError:
        return NotFittedError
    return type("NotFittedError", (NotFittedError, SkNotFittedError),
                {"__module__": __name__, "__doc__": NotFittedError.__doc__})


# --------------------------------------------------------------------------- #
#  scorers
# --------------------------------------------------------------------------- #
_SIGNS = {"log_score": 1.0, "crps": -1.0, "rmse": -1.0, "mae": -1.0, "interval_score": -1.0}


class _PredictiveScorer:
    """A picklable scikit-learn scorer; see `predictive_scorer`."""

    def __init__(self, metric, level=0.95):
        self.metric, self.level = metric, level

    def __call__(self, estimator, X, y):
        y = _target(y, None)
        estimator, X = _final_estimator(estimator, X)
        if self.metric == "log_score":
            v = float(np.mean(estimator.predict_logpdf(X, y)))
        elif self.metric == "crps":
            v = estimator.crps(X, y)
        elif self.metric in ("rmse", "mae"):
            e = estimator.predict(X) - y
            v = float(np.sqrt(np.mean(e ** 2)) if self.metric == "rmse" else np.mean(np.abs(e)))
        else:
            lo, hi = estimator.predict_interval(X, level=self.level).T
            alpha = 1 - self.level
            v = float(np.mean(hi - lo + (2 / alpha) * (np.maximum(lo - y, 0)
                                                       + np.maximum(y - hi, 0))))
        return _SIGNS[self.metric] * v

    def __repr__(self):
        return f"predictive_scorer({self.metric!r})"


def _final_estimator(estimator, X):
    """For a Pipeline, X transformed by every step but the last, and the last step (whose
    probabilistic methods a Pipeline does not expose); otherwise (estimator, X)."""
    steps = getattr(estimator, "steps", None)
    if steps is None:
        return estimator, X
    for _, step in steps[:-1]:
        if step is not None and step != "passthrough":
            X = step.transform(X)
    return _final_estimator(steps[-1][1], X)


def predictive_scorer(metric="crps", level=0.95):
    """A scikit-learn scorer for a `SubsetMixtureRegressor` (or a Pipeline ending in one).

    metric : {"crps", "log_score", "rmse", "mae", "interval_score"}. Following
    scikit-learn, higher is better, so losses are negated: ``"crps"`` returns minus
    the mean CRPS. ``"interval_score"`` is the Winkler score of the central `level`
    interval.

    >>> GridSearchCV(SubsetMixtureRegressor(), grid, scoring=predictive_scorer("crps"))  # doctest: +SKIP
    """
    if metric not in _SIGNS:
        raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(_SIGNS)}.")
    return _PredictiveScorer(metric, level)
