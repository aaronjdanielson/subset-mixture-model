# Changelog

All notable changes to `subset-mixture-model` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/); the project uses semantic
versioning.

## [2.0.2]

The installed package is unchanged from 2.0.1. This release archives corrected
experiment scripts and the data scripts used to reproduce the paper.

### Fixed (results change)
- **CRPS-tuned categorical kernel baseline** (`LiRacineCRPS` in
  `experiments/kernel_baseline.py`) evaluated its objective in single precision.
  L-BFGS-B takes its gradient from finite differences with steps of about 1e-8, below
  the resolution of float32, so the search stopped short of the optimum and the
  selected bandwidths depended on the machine. The objective is now evaluated in
  double precision.
- **Kernel-cell CRPS on SGEMM** (`experiments/hsmm_large.py`) is integrated over
  16,384 grid points instead of 2,048. The bandwidths selected on SGEMM are small,
  and the coarser grid overstated the CRPS by up to 0.5%.

### Added
- `experiments/download_data.py` downloads the benchmark datasets, builds the splits
  used in the paper, and verifies them by checksum; `experiments/run_all.sh` now
  calls it.
- `experiments/download_nba.py` retrieves the NBA attendance data from the
  statistics interface of NBA.com. A reported attendance of 0 is treated as missing,
  except for the Toronto Raptors home games played without spectators (2021-12-31 to
  2022-02-12).
- Reproduction steps in the README.
- `catboost`, `pyarrow`, and `requests` in the `experiments` extra.

### Changed
- The scikit-learn estimator check that scikit-learn 1.6.0-1.7.0 cannot run on
  categorical input is now skipped, with the reason, instead of being marked as an
  expected failure.
- `experiments/liracine_crps_bench.py` no longer passes `max_tasks_per_child` to
  `ProcessPoolExecutor`, which can hang on Python 3.11.

## [2.0.1]

Fixes from a review of the 2.0.0 release.

### Fixed (results change)
- **CRPS of the Student-t mixtures** (`SMM`, `HRSMM`, `smm.scalable.StudentHSMM`, and
  `SubsetMixtureRegressor` with Student-t cells on either engine) was a plain
  trapezoid rule across the jump of the integrand at the outcome, with errors of up
  to about 2% for a single outcome; they largely cancel in a mean over many outcomes
  (0.02-0.17% on the paper's benchmarks). The new `smm.scoring.crps_standardized`
  splits the grid cell that holds the outcome, integrates the tails beyond the grid,
  and removes the trapezoid rule's leading error; the relative error is below 5e-5
  against closed forms and adaptive quadrature, and the two engines now agree to
  1e-6. The docs no longer call the CRPS exact: the Student-t mixture has no
  closed-form CRPS, and the score is computed by numerical integration of the exact
  mixture CDF.
- **Missing values in raw categorical columns** (`CategoryEncoder`, used by `SMM` and
  `HRSMM`) were coded like categories unseen in training, so an unseen category at
  prediction matched the cell of the training rows whose value was missing. A missing
  value is now a level of its own (`<missing>`), and an unseen value matches no
  cell. `SubsetMixtureRegressor` rejects missing values and is unaffected.

### Fixed
- `weight_draws(importance=True)` (and `laplace.sample_weights` with `post`) returned
  `oversample * n_draws` draws when the model has a single subset; it returns
  `n_draws`.
- README: the examples after the scikit-learn section reused the name `model` and
  undefined names, so eight of them failed. They now run in order, and
  `tests/test_readme.py` runs every Python example in the README. The introduction no
  longer describes weight uncertainty as a fourth part of the predictive variance.

### Added
- Continuous integration (GitHub Actions): tests on Linux (Python 3.9, 3.11, 3.13)
  and macOS, and a build job that checks the distributions and runs the sdist's tests
  against the installed wheel.

## [2.0.0]

First release since 1.0.0. It adds the **Hierarchical SMM** family (parent-pooled
Student-t cells, kernel cells, and scalable versions of both) and fixes several
errors in 1.0.0. **Some results differ from 1.0.0**; the fixes that change outputs
are listed first under *Fixed*. The public API is otherwise backward-compatible:
nothing was removed or renamed, and `SMM(features, target).fit(...)` with
`.predict / .nll / .crps / .interval / .pit`, the diagnostics and `SubsetPrior`
work as before.

### Fixed (results change)
- **Plug-in NLL off by ~8.86 nats.** The plug-in Gaussian cells (`mode="plugin"`)
  are stored as Student-t components with very large degrees of freedom; in float32
  the normalizer `lgamma((df+1)/2) - lgamma(df/2)` collapsed to zero, inflating every
  plug-in log density by about 8.86 nats. The normalizer is now computed in float64,
  and components with `df >= cells.GAUSSIAN_DF` (1e7) use the exact Gaussian
  density, CDF and interval. NIG/Student-t components (the default) change only at
  float32 rounding level.
- **Cross-fitting leaked the held-out outcomes through the prior.** The
  empirical-Bayes prior (global mean and variance) that centers and scales each
  cell was estimated once on all rows and shared across folds. It is now estimated
  within each fold from that fold's training rows, and the fallback used when no cell
  is observed is per row and out-of-fold. Fitted weights, and therefore predictions,
  change slightly.
- **Predictive standard deviation double-counted weight uncertainty.**
  `predict_with_uncertainty` and `predictive_variance(...)["total"]` added the
  Laplace term D (the delta-method variance of the fitted mean under weight
  uncertainty) to the mixture variance A + B + C. Integrating over the weights with
  the components fixed gives the mixture at the mean weights, whose disagreement term
  C already contains that variation, so D is no longer added: `std**2 = A + B + C`,
  exactly the variance of the distribution that NLL, CDF, intervals and CRPS use.
  The epistemic component is now B + C, and the epistemic share in reports excludes
  D. D is still reported in `predictive_variance(...)["D"]`.
- **`interval(include_weight_uncertainty=True)`** now widens the exact mixture
  interval by the factor `sqrt((A + B + C + D) / (A + B + C))`. It is a
  conservative sensitivity band, not the interval of a predictive distribution.
- **Laplace weight uncertainty.** The approximation took the curvature of the MAP
  objective in the logits (Dirichlet exponents alpha - 1) and a pseudo-inverse that
  dropped flat directions. With a flat likelihood (two identical predictors) it gave a
  variance of 1.25 for a weight in [0, 1] at `alpha0=0.1`, and 0 at `alpha0=0`
  (exact: 0.078 and 0.083). It is now the Laplace approximation in the softmax basis
  (MacKay 1998), whose change of variables gives exponents alpha; its Hessian
  (analytic) is inverted on the directions that change the weights, keeping flat
  directions at the prior's spread, and it is **centred at the mode of the logit
  density** (`laplace.laplace_logits`), not at the fitted logits. In a two-subset
  example the 2.5% quantile of a weight was 0.68 against an exact 0.93; it is now 0.88.
  `weight_draws(importance=True)` reweights the Laplace draws by the exact posterior
  density and resamples (0.93 on that example); with many subsets its effective
  sample size is often too small, so it is opt-in and warns when it is.
  `weight_intervals` and `order_mass_intervals` are quantiles of weight draws, so
  they stay in [0, 1], and now also report the posterior median. The intervals
  describe the working posterior of the cross-fitted training objective; the fitted
  weights are early-stopped on validation NLL when `val_df` is given and can lie
  outside them (on the NBA benchmark the fitted order-2 mass is 0.42 against a
  posterior interval of [0.70, 0.85], and the fitted weights forecast better on
  validation and test data). This affects `laplace=True` output only (weight
  intervals, the sensitivity D, and `include_weight_uncertainty`), not fitted weights
  or predictive distributions.
- **Kernel-cell scores depended on other rows' outcomes.** `KernelSMM.score` and
  `KernelHSMM.score` built their evaluation grid from the range of the outcomes being
  scored, so one row's interval and CRPS moved when another row's outcome changed. The
  grid is now fixed by the training data (`scoring.outcome_free_grid`).
- **Kernel-cell scores truncated the Student-t root.** The fixed grid cut off the
  heavy tails of the root component: for an unseen category the 95% interval was
  clipped to the grid ([-4, 4] against an exact [-6.51, 6.51]) and the CRPS of an
  outcome at 50 was 41.43 against 48.27. Beyond the grid the CRPS is now integrated
  by Gauss-Legendre rules on mapped half-lines and quantiles are found by bisection
  (`scoring.crps_on_grid`, `scoring.quantile_on_grid`), and the grid cell holding
  the outcome is split at it rather than integrated across the jump. Kernel-cell
  CRPS agrees with quadrature to about 1e-6 relative; on the benchmark splits it
  changes by at most 0.2% (mostly well under 0.1%), and log scores, NLL and
  coverage do not change.
- **Distinct numeric categories collapsed.** `CategoryEncoder` truncated numeric
  columns to integers, so levels 0.1 and 0.9 shared a cell, and it converted integer
  columns to float, so IDs above 2^53 (2^53 and 2^53 + 1) shared one. Only
  integer-valued numeric columns with values in [-2^31, 2^31) are now passed through
  as codes, checked in their own dtype; others (non-integer values, large IDs) are
  coded as labels and keep their original values, and a value unseen in training
  matches no cell.
- **`HRSMM` ignored top-level `kappa0` and `a0`.** The hierarchical cells read
  `HierarchicalCellConfig`, so `HRSMM(..., kappa0=5)` had no effect. A top-level value
  now sets the config when `hierarchy` is not given, and conflicting values raise.
- **Rows with no positively weighted cell** (for example the single-subset benchmark
  of `compare_smm_variants` at a level that subset never saw) gave a NaN likelihood
  and a zero-width interval; they now use the prior predictive, like rows with no
  observed cell.
- **`explain()` for an input with no observed cell** returns the prior-predictive
  forecast as a single order-0 row instead of failing.
- `KernelSMM.score` no longer imports from the repository's `experiments/` folder
  (it failed when the package was installed from the wheel).

### Known limitations
- Some fitted quantities still use outcome information from the whole training set
  rather than out of fold: the kernel cells' rule-of-thumb bandwidth scale
  (`1.06 sd(y) n^(-1/5)`, one scalar), the optional reliability gate, and the
  experimental universe-discovery module.
- Kernel-cell bandwidth selection evaluates validation CRPS on a grid that spans the
  validation outcomes.

### Added
- **`SubsetMixtureRegressor`**, a scikit-learn-style regressor over the package's
  estimators (`cells="student"|"kernel"`, `pooling="parents"|"global"`,
  `engine="auto"|"lattice"|"pattern"`). `fit(X, y)` takes arrays or DataFrames of
  categorical values and holds out a validation share; `predict(X, return_std=)`,
  `predict_interval`, `predict_quantiles`, `predict_cdf`, `predict_logpdf`,
  `sample` (exact draws from the predictive distribution at the fitted weights), `score`
  (mean log predictive density), `crps`, `explain` and `subset_weights_`. It
  implements `get_params`/`set_params` and scikit-learn's tags without depending on
  scikit-learn, works with `clone`, `Pipeline`, `GridSearchCV` and `cross_val_score`,
  and passes scikit-learn's estimator checks. `predictive_scorer(metric)` gives
  scorers for CRPS, log score, RMSE, MAE and the interval score; they also work on a
  `Pipeline` that ends in the regressor.
- `predict` methods on `KernelSMM`, `StudentHSMM` and `KernelHSMM`;
  `KernelHSMM.observation_weights` and `root_params`;
  `provenance.contribution_table`.
- **Hierarchical SMM (`HRSMM`)**, an `SMM` subclass whose cells are pooled toward
  their lower-order parents: each cell's prior location and scale are a precision
  weighted mix of the cells obtained by dropping one feature, and the pseudo-count
  grows with order (`order_gamma`). `HierarchicalCellConfig` separates what is
  borrowed — `pool_location`, `pool_scale`, `parent_policy`
  (`"inverse_variance_mixture"` or `"equal"`) — so each part can be ablated. An
  optional row-local reliability gate (`ReliabilityGateConfig`) is neutral in the
  benchmarks and off by default. `compare_hrsmm_variants` runs the ablation ladder.
- **Kernel cells (`KernelSMM`, experimental)**: the same hierarchy and mixture, with
  each cell's predictive distribution a kernel density of its training responses.
  Bandwidth and `gamma` are selected on validation CRPS (rules `"paired"`, `"1se"`,
  `"min"`); `score(df, bins=...)` adds the log score of interval-recorded outcomes;
  `observation_weights` and `cdf_at` expose the predictive distribution.
- **Scalable estimators (`smm.scalable`, experimental)**: `StudentHSMM` and
  `KernelHSMM` compute H-SMM and H-SMM-K in pattern space (per-query sums over the
  set of features each training row shares with the query, with superset/subset
  transforms), for many rows and up to 15 features with all `2^D - 1` subsets. At
  default settings they reproduce `HRSMM` and `KernelSMM` exactly
  (`tests/test_scalable.py`); `fit_rows`/`val_rows` subsampling, component pruning
  and a binned kernel CDF are available for very large data.
- **Provenance** (`smm.provenance`, `SMM.explain_observations`): the forecast mean of
  `SMM` and `HRSMM` is an exact weighted average of training outcomes;
  `observation_weights` returns the weights and `explain_observations` the signed
  contributions grouped by the features each training row shares with the input.
- `smm.scoring` (`interval_prob_std`, `log_score_terms`) for the log score of
  interval-recorded outcomes.
- `smm.sparse` subpackage: sparse-cube utilities (`SparseCube`, `OOFLogScoreCache`,
  cell sufficient-statistic helpers).
- `cells.student_t_params_from_arrays` (NIG predictive parameters with per-cell prior
  arrays); `crossfit_components(maker_class=..., maker_kwargs=...)`; additional
  out-of-fold terms in the `crossfit_components` output (`n`, `e_sigma2`, `var_mu`,
  `orders`, `global_var`).
- `smm.__version__`; top-level exports `KernelSMM`, `observation_weights`,
  `explain_observations`.
- Experimental universe-discovery module (`smm.universe_discovery`), import-only and
  not part of the top-level API.

### Changed
- `crossfit_components(...)["fallback"]` is now a tuple of per-row tensors
  (location, scale², df) rather than three scalars.
- **Vectorized cell machinery (results unchanged).** `SubsetMaker` builds its cell
  lookup with a `ravel_multi_index` + `bincount` factorization and answers batch
  queries with a hash join instead of a per-subset `groupby` and a per-row loop.
  Outputs are identical; fits are up to 2–6× faster on large dictionaries and batch
  prediction 3–13× faster.

## [1.0.0]

First stable release of the revised method: cross-fitted out-of-fold weight learning,
conjugate Normal-Inverse-Gamma → Student-t cells with an exact mixture predictive
(NLL / CDF / CRPS / central intervals / PIT), the four-part predictive-variance
decomposition, Laplace posterior over the mixture weights, raw-categorical support
with label preservation, first-class `SubsetPrior`, and the diagnostics / reliability
reports. The plug-in Gaussian behavior of the first version remains reachable via
`mode="plugin", cross_fit=False`.
