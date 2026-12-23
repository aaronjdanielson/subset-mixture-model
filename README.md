# Subset Mixture Model (SMM)

[![PyPI version](https://badge.fury.io/py/subset-mixture-model.svg)](https://pypi.org/project/subset-mixture-model/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25245139.svg)](https://doi.org/10.5281/zenodo.25245139)

**SMM** is an interpretable, uncertainty-aware regression method for data with
categorical features. It learns a global convex mixture over *subset-induced
partition estimators*—one per non-empty feature subset—and returns a full
predictive distribution together with a transparent account of *why* each
prediction has the value and the uncertainty it does.

SMM is a genuinely probabilistic method:

- **Cross-fitted weights** — subset cell means are multiway target encodings, so
  the mixture weights are learned on out-of-fold statistics to avoid target
  leakage (small, high-order cells no longer get to memorize the response).
- **Conjugate Student-t cells** — each cell uses a Normal-Inverse-Gamma
  posterior, so its predictive component is a Student-t that widens and grows
  heavy tails in sparse cells (the plug-in Gaussian is the large-sample limit).
- **Exact mixture inference** — the log density and CDF are those of the mixture of
  Student-t components itself (no Gaussian approximation); central intervals invert
  that CDF by bisection, and CRPS integrates it numerically (relative error below
  5e-5).
- **Predictive variance in three parts** — within-cell noise, cell-estimation
  uncertainty, and disagreement between subset resolutions add up to the variance
  of the mixture. Uncertainty in the mixture weights (Laplace) is reported
  separately, as the sensitivity of the forecast mean.
- **Interpretation as diagnostics** — the learned weights are summarized by
  entropy, effective number of subsets, order-level mass, and concentration,
  rather than claimed to be a sparse ANOVA decomposition.
- **Provenance** — the forecast mean is an exact weighted average of training
  outcomes; `explain_observations` shows which historical rows carry it.
- **Hierarchical and kernel cells (experimental)** — `HRSMM` pools each cell toward
  its lower-order parents, `KernelSMM` gives cells kernel densities, and
  `smm.scalable` fits both on large data.

---

## Installation

```bash
pip install subset-mixture-model
```

Import as `smm`:

```python
import smm
```

Requires `torch>=2.0`, `numpy`, `pandas`, `scipy`. `plot_calibration` also needs
`matplotlib`.

---

## Quickstart

```python
import numpy as np
import pandas as pd
from smm import SMM

# --- synthetic data: a main effect (region) + an interaction (season x tier) ---
rng = np.random.default_rng(0)
N = 2000
region = rng.integers(0, 2, N)
season = rng.integers(0, 3, N)
tier   = rng.integers(0, 2, N)
y = 5.0 * region + 3.0 * (season == 1) * tier + rng.normal(0, 2.0, N)
df = pd.DataFrame({"region": region, "season": season, "tier": tier, "y": y})

train, val, test = df[:1400], df[1400:1700], df[1700:]
features, target = ["region", "season", "tier"], "y"

# --- fit: cross-fitted weights + conjugate Student-t cells + Laplace UQ ---
model = SMM(features, target, kappa0=1.0, lam=0.5).fit(train, val)

# --- point prediction and a full predictive distribution ---
mean = model.predict(test)
mean, std = model.predict_with_uncertainty(test)
lo, hi = model.interval(test, level=0.95)          # exact mixture interval

y_test = test[target].values
print("RMSE :", np.sqrt(np.mean((mean - y_test) ** 2)).round(3))
print("NLL  :", round(model.nll(test, y_test), 3))
print("CRPS :", round(model.crps(test, y_test), 3))
print("cov95:", round(float(((y_test >= lo) & (y_test <= hi)).mean()), 3))
```

### scikit-learn-style interface

`SubsetMixtureRegressor` wraps the estimators below behind the usual
`fit(X, y)` / `predict(X)` interface. It follows scikit-learn's conventions without
depending on scikit-learn, so it works with `clone`, `Pipeline`, `GridSearchCV` and
`cross_val_score`, and it passes scikit-learn's own estimator checks.

```python
from smm import SubsetMixtureRegressor, predictive_scorer

X = df[features]                           # any hashable categorical values
reg = SubsetMixtureRegressor().fit(X[:1700], y[:1700])     # holds out 20% for selection

mean, std = reg.predict(X[1700:], return_std=True)
lo, hi = reg.predict_interval(X[1700:], level=0.9).T
q = reg.predict_quantiles(X[1700:], (0.1, 0.5, 0.9))         # shape (n, 3)
F = reg.predict_cdf(X[1700:], y[1700:])                      # PIT values
draws = reg.sample(X[1700:], n_draws=1000, random_state=0)   # shape (n, 1000)
reg.score(X[1700:], y[1700:])              # mean log predictive density (higher is better)
reg.crps(X[1700:], y[1700:])               # mean CRPS (lower is better)
reg.explain(X[1700:].iloc[[0]])            # training rows behind one forecast
reg.subset_weights_.head()                 # fitted weight of each feature subset
```

The examples below use the `SMM` model fitted in the Quickstart.

| Parameter | Default | Meaning |
|---|---|---|
| `cells` | `"student"` | `"student"` (conjugate Student-t cells) or `"kernel"` (kernel-density cells) |
| `pooling` | `"parents"` | pool each cell toward its drop-one parents (H-SMM) or toward the root (`"global"`) |
| `order_gamma` | `(0, 0.5, 1)` | growth of pooling strength with order; the best on validation is kept |
| `engine` | `"auto"` | `"lattice"` (all subsets' cells; supports `max_order`) or `"pattern"` (many rows, ≤ 15 features) |
| `validation_fraction` | `0.2` | share held out when `fit` gets no `X_val, y_val` |

`score` is the mean log predictive density, a proper scoring rule and the criterion
the weights are fitted by, so `GridSearchCV` selects by it by default (it is not
R²). For other criteria pass `scoring=predictive_scorer("crps")` (also
`"log_score"`, `"rmse"`, `"mae"`, `"interval_score"`). Every column is treated as
categorical, and levels unseen in `fit` simply match no cell; bin continuous
features first (the estimator warns when a column looks continuous).

### Why this prediction? Uncertainty decomposition

```python
mean, std, aleatoric_std, epistemic_std = model.predict_with_uncertainty(
    test, return_components=True
)
# std**2 == aleatoric**2 + epistemic**2  (within-cell noise vs. everything else)
```

Mixture-weight uncertainty (Laplace) is reported separately: it is not part of
`std`, and `model.interval(test, include_weight_uncertainty=True)` widens intervals
by it. The Laplace approximation is taken in the softmax basis and centred at the
mode of the weights' working posterior (the cross-fitted training likelihood with
the Dirichlet prior). When `val_df` is given the fitted weights are early-stopped on
validation NLL, so they can differ from that posterior's centre; `weight_intervals()`
reports both the fitted weight and the posterior median.

### Which interactions matter? Global diagnostics

```python
print(model.weight_table(top_k=5))     # subsets ranked by learned weight
print(model.diagnostics())             # H, N_eff, HHI, order-level mass M_k
```

`diagnostics()` returns the concentration of the weight distribution. Diffuse
weights (large `N_eff`) are an honest signal that *no* sparse subset explanation
dominates—prediction draws on many comparable resolutions—while concentrated
weights identify a few dominant interactions.

### Why *this* prediction? Local contributions

```python
row = test.iloc[[0]]
print(model.explain(row))     # per-subset contributions; they sum to the prediction
```

---

## What the model gives you

| Method | Returns |
|---|---|
| `SMM(features, target, ...)` | estimator; key knobs `kappa0` (shrinkage), `alpha0`,`lam` (order-aware prior), `K` (folds), `mode` (`"nig"`/`"plugin"`), `max_order` |
| `.fit(df, val_df=None)` | cross-fit → optimize weights (early-stop on `val_df`) → Laplace |
| `.predict(df)` | predictive mean |
| `.predict_with_uncertainty(df, return_components=)` | mean, std [, aleatoric, epistemic] |
| `.nll / .crps` | proper scores of the mixture: exact log score; CRPS by numerical integration of the exact CDF |
| `.interval(df, level)` | exact central interval via bisection on the mixture CDF |
| `.weight_table / .diagnostics / .explain` | interpretability outputs |

Lower-level building blocks are also exported: `SubsetMaker`, `crossfit_components`,
`SubsetMixturePredictor`, `compute_posterior_covariance`, `predict_with_uncertainty`,
`NIGPrior`, `weight_table`, `weight_diagnostics`, `calibration_stats`.

To reproduce the first-version plug-in behavior, use
`SMM(..., mode="plugin", cross_fit=False)`.

---

## Subset priors, raw categoricals, and reports

**Raw categorical columns** are accepted directly — SMM encodes them internally and
preserves labels, so `explain()` and `cell_table()` show `arena=MSG, day=Saturday`
rather than integer codes. A missing value (`None`, `NaN`) in a label column is a
level of its own, shown as `<missing>`; a value not seen in training matches no
cell, so its forecast rests on the subsets that leave that feature out.

**Control the prior over subsets** with a chainable `SubsetPrior`:

```python
from smm import SMM, SubsetPrior

prior = (SubsetPrior.order_decay(lam=0.6, strength=0.5)          # favor low order
         .boost_subset(("season", "tier"), factor=4.0)           # domain belief
         .penalize_order_ge(3, factor=0.2)
         .exclude_contains("region"))                            # hard governance mask

governed = SMM(features, target, subset_prior=prior).fit(train, val)
```

Bases: `uniform`, `order_decay`, `prefer_orders`. Soft modifiers: `boost_subset`,
`boost_features`, `boost_group_interactions`, `penalize_order_ge`. Hard masks:
`exclude_contains`, `exclude_order_ge`, `include_only`.

**Inspection & governance utilities:**

| Method | What it shows |
|---|---|
| `.explain(row, centered=True, by_order=)` | per-subset (or per-order) local contributions as *lift vs. baseline* |
| `.cell_table(subset, sort_by=)` | the learned NIG cells: `n`, posterior mean, predictive sd, shrinkage |
| `.reliability_report(df)` | per-row valid-subset mass, effective cell support `n_eff`, fallback flag |
| `.weight_intervals() / .order_mass_intervals()` | Posterior medians and intervals of weights / order mass `M_k` (quantiles of Laplace weight draws, `.weight_draws()`; `importance=True` reweights them by the exact posterior) |
| `.calibration_stats(df, y) / .pit(df, y)` | exact-mixture coverage and PIT values |
| `.interval(df, include_weight_uncertainty=True)` | intervals inflated for mixture-weight uncertainty |
| `compare_smm_variants(train, test, features, target)` | one-call table over plug-in / NIG / cross-fit / uniform / best-subset |

---

## Hierarchical SMM (experimental)

`HRSMM` is a drop-in `SMM` subclass that shrinks each higher-order cell toward its
lower-order **parents** (an inverse-variance mixture of the immediate parent cells)
instead of only toward the global mean, with the shrinkage strength growing with
interaction order. Across the paper's benchmarks the parent-centered cells improve
distributional accuracy (NLL), so the recommended configuration is **hierarchy on**;
an optional row-local reliability gate is available but is neutral on those datasets
and off by default.

```python
from smm import HRSMM, HierarchicalCellConfig, compare_hrsmm_variants

hmodel = HRSMM(features, target,
               hierarchy=HierarchicalCellConfig(order_gamma=0.5)).fit(train, val)
hmodel.predict(test); hmodel.nll(test, y_test); hmodel.interval(test)   # same API as SMM

# ablation ladder: {smm, hierarchy_only, gate_only, full}
compare_hrsmm_variants(train, test, features, target, val_df=val)
```

**What the hierarchy borrows.** `HierarchicalCellConfig` separates the parts of the
pooling, so each can be switched off on its own:

| Option | Default | Effect |
|---|---|---|
| `order_gamma` | `0.5` | pseudo-count grows with order: `kappa_k = kappa0 * exp(order_gamma * (k - 1))` |
| `pool_location` | `True` | center each cell's prior mean on its parents (`False`: on the grand mean) |
| `pool_scale` | `True` | center each cell's prior variance on its parents' predictive variance plus their disagreement (`False`: on the global variance) |
| `parent_policy` | `"inverse_variance_mixture"` | weight parents by `(n_p + 1) / V_p`; `"equal"` weights them equally |

`pool_location=False, pool_scale=False, order_gamma=0` gives the ordinary,
globally centered SMM cells.

It shares SMM's exact-mixture predictive, cross-fitting, and diagnostics. It is
experimental: the interface may change, and for a stable, well-characterized model the
plain `SMM` remains the default.

---

## Which training rows drive a forecast? Provenance

Every fitted cell location is a convex combination of training outcomes, so the
forecast mean of `SMM` and `HRSMM` is an exact weighted average of the training
responses, `E[Y | x] = sum_i A_i(x) y_i` with `A_i(x) >= 0` summing to one.
`explain_observations` groups the training rows by the set of features they share
with the query; each row is in exactly one group, so the contributions add up to the
forecast minus the baseline (the training mean by default).

```python
row = test.iloc[[0]]
table = model.explain_observations(row)        # or smm.explain_observations(model, row)
print(table[["shared_features", "rows", "weight", "mean_y", "contribution"]])
print(table.attrs["predicted_mean"], table.attrs["ess"])   # forecast; effective rows

A, info = smm.observation_weights(model, row)  # A_i(x) for every training row
```

`A(x)` explains the forecast **mean**; intervals come from the full mixture
distribution. The weights are a realized decomposition: the mixture and parent
weights were themselves fitted from the outcomes, so `A_i(x)` is not a derivative of
the forecast in `y_i`.

---

## Kernel cells (experimental)

`KernelSMM` (H-SMM-K) keeps the hierarchy and the mixture but replaces each cell's
Student-t with a kernel density of the cell's training responses, pooled toward its
parents the same way. The predictive distribution is then a weighted kernel density
of the training responses, which can follow skewed, multimodal or bounded outcomes
that a Student-t cannot. The root is a heavy-tailed Student-t by default
(`root="student"`).

```python
from smm import KernelSMM

k = KernelSMM(features, target).fit(train, val)   # selects bandwidth and gamma on val CRPS
metrics, rows = k.score(test)                     # RMSE, NLL, CRPS, Cov95, IS95, Width
A, root_share = k.observation_weights(test)       # weight of every training row, per query
F = k.cdf_at(test, y_test)                        # predictive CDF at given points (e.g. PIT)
```

The bandwidth multiple and `gamma` are selected on the validation split by CRPS (the
log score is unbounded as the bandwidth shrinks when outcomes are tied).
`select="paired"` (default) takes the largest bandwidth whose validation CRPS is
within one paired standard error of the best; `"1se"` and `"min"` are also kept, and
`k.use("min")` switches. Pass `bins=(lo, hi)` to `score` to add the log score of
an interval-recorded outcome (e.g. a value rounded to whole units).

---

## Large data: `smm.scalable` (experimental)

`smm.scalable` computes the same two estimators for many rows (the paper fits them
on up to 169,120 training rows) with up to 15 features and the full set of `2^D − 1`
subsets:

```python
from smm.scalable import StudentHSMM, KernelHSMM

h = StudentHSMM(features, target).fit(train, val)    # = HRSMM, best of gamma in {0, 0.5, 1}
metrics, rows = h.score(test)

hk = KernelHSMM(features, target).fit(train, val)    # = KernelSMM
metrics, rows = hk.score(test)
```

For a query `x` and a training row `j`, the set of features on which they agree (a
D-bit pattern) decides which of `x`'s cells contain `j`. Every cell statistic at `x`
is therefore a superset sum over patterns, accumulated in one pass over (query,
training row) pairs; the observation weights take `O(D 2^D)` per query. Queries are
processed in blocks, so memory stays bounded.

At their default settings both classes reproduce the package estimators exactly
(`tests/test_scalable.py`). Options for very large data:

| Option | Class | Effect |
|---|---|---|
| `fit_rows`, `val_rows` | both | fit the mixture weights (and bandwidth) on a subsample; cell statistics and predictions still use every row, and the Dirichlet prior keeps its full-data strength |
| `prune_eps`, `prune_max` | `StudentHSMM` | evaluate CDF-based scores on the components holding `1 - prune_eps` of each query's weight |
| `exact=False`, `G` | `KernelHSMM` | evaluate the CDF after binning the training responses onto `G` grid nodes |
| `threads` | both | torch threads (and scoring threads for `StudentHSMM`) |

Means and log densities stay exact under every option. The interface may change.

---

## Method summary

For each non-empty feature subset *s*, SMM groups the training data by the values
of *s* and models each resulting cell with a conjugate Normal-Inverse-Gamma
posterior, giving a Student-t predictive component. A single global simplex
weight vector π over all subsets is learned by MAP under an (optionally
order-aware) Dirichlet prior, using out-of-fold cell statistics. The predictive
distribution is the mixture ∑ₛ πₛ · tₛ. Uncertainty in π is summarized by a
Laplace approximation in the low-dimensional logit space and reported separately
from the predictive distribution.

SMM is intended for problems whose predictive structure is concentrated in a
modest number of naturally categorical features (full powerset for *D ≤ 8*;
order-restricted for larger *D*). It is a transparent, uncertainty-aware
alternative to gradient-boosted trees in that regime, not a general replacement.

---

## Reproducing the paper

```bash
git clone https://github.com/aaronjdanielson/subset-mixture-model
cd subset-mixture-model
pip install -e ".[experiments]"
```

**Data.** One command downloads every public dataset, builds the splits, and compares
each file with the SHA-256 checksum of the one used in the paper:

```bash
python experiments/download_data.py        # nine datasets, under a minute
python experiments/download_data.py nba    # NBA attendance, two to three hours
```

NBA attendance comes from the NBA's statistics interface, one request per game. The
download can be stopped and started again. The paper used the same games compiled from
Basketball-Reference, so a few attendance figures can differ between the sources. The
NBA's [terms of use](https://www.nba.com/termsofuse) limit its statistics to news
reporting and private, non-commercial use, with attribution to NBA.com, so the data
are not redistributed here.

**Main benchmarks** (six datasets, ten seeds), in this order:

```bash
python experiments/hsmm_benchmarks.py run        # H-SMM, SMM, and the baselines
python experiments/hsmm_benchmarks.py combine
python experiments/kernel_cells_bench.py run     # H-SMM-K, SMM-K, kernel estimator (LS-CV)
python experiments/kernel_cells_bench.py merge
python experiments/liracine_crps_bench.py run    # kernel estimator, CRPS-tuned
python experiments/liracine_crps_bench.py merge
python experiments/hsmm_tables.py                # tables and the numbers in the text
```

Scores are written to `results_manifest/hsmm_benchmarks.parquet`, one row per dataset,
method, and seed, and the LaTeX tables to `paper/tables/`.

**Other results.** Each script documents its steps at the top of the file.

| Result | Script in `experiments/` |
|---|---|
| Worked NBA example (Figures 1 and 2) | `hsmm_worked_example.py` |
| Gains by training support | `hsmm_support.py` |
| Calibration | `hsmm_calibration.py` |
| Continuous predictor (Diamonds with carat) | `hsmm_mixed.py` |
| NBA with predictors from earlier games (binned, or as an offset) | `hsmm_nba_continuous.py` |
| Fourteen-feature Ames Housing | `hsmm_hd.py` |
| Large data (SGEMM, Black Friday) | `hsmm_large.py` |
| Pooling controls: parents or a smaller root share (benchmarks; SGEMM) | `hsmm_root_controls.py`, `sgemm_controls.py` |
| Risk simulation | `hsmm_risk_sim.py` |
| Additive versus alternating pair effects | `hsmm_mechanism_sim.py` |

---

## Citation

```bibtex
@article{danielson2026hsmm,
  title   = {Hierarchical Subset Mixtures for Probabilistic Regression
             with Categorical Predictors},
  author  = {Danielson, Aaron John},
  journal = {Under review},
  year    = {2026},
}
```

To cite the software, use its Zenodo record. The DOI
[10.5281/zenodo.25245139](https://doi.org/10.5281/zenodo.25245139) always resolves to
the latest release; each release also has its own DOI (2.0.0:
[10.5281/zenodo.25245140](https://doi.org/10.5281/zenodo.25245140); 2.0.1:
[10.5281/zenodo.25296566](https://doi.org/10.5281/zenodo.25296566)).

```bibtex
@software{danielson2026smm,
  title   = {subset-mixture-model},
  author  = {Danielson, Aaron John},
  year    = {2026},
  version = {2.0.2},
  doi     = {10.5281/zenodo.25245139},
  url     = {https://github.com/aaronjdanielson/subset-mixture-model},
}
```

## License

MIT © Aaron John Danielson
