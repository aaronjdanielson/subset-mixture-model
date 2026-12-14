# Changelog

All notable changes to `subset-mixture-model` are documented here. The format
follows [Keep a Changelog](https://keepachangelog.com/); the project uses semantic
versioning.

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
- **`explain()` for an input with no observed cell** returns the prior-predictive
  forecast as a single order-0 row instead of failing.
- `KernelSMM.score` no longer imports from the repository's `experiments/` folder
  (it failed when the package was installed from the wheel).

### Added
- **`SubsetMixtureRegressor`**, a scikit-learn-style regressor over the package's
  estimators (`cells="student"|"kernel"`, `pooling="parents"|"global"`,
  `engine="auto"|"lattice"|"pattern"`). `fit(X, y)` takes arrays or DataFrames of
  categorical values and holds out a validation share; `predict(X, return_std=)`,
  `predict_interval`, `predict_quantiles`, `predict_cdf`, `predict_logpdf`, `score`
  (mean log predictive density), `crps`, `explain` and `subset_weights_`. It
  implements `get_params`/`set_params` and scikit-learn's tags without depending on
  scikit-learn, works with `clone`, `Pipeline`, `GridSearchCV` and `cross_val_score`,
  and passes scikit-learn's estimator checks. `predictive_scorer(metric)` gives
  scorers for CRPS, log score, RMSE, MAE and the interval score.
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
