"""Subset Mixture Model (SMM): interpretable probabilistic aggregation of
subset-induced partition estimators for categorical regression."""

from .cells import NIGPrior
from .subset_maker import SubsetMaker
from .model import (
    SubsetWeightsModel,
    SubsetDataset,
    ComponentDataset,
    order_aware_alpha,
    subset_mixture_neg_log_posterior,
    subset_mixture_mse,
)
from .crossfit import crossfit_components
from .predictor import SubsetMixturePredictor
from .laplace import (
    compute_posterior_covariance,
    predict_with_uncertainty,
    coverage,
)
from .diagnostics import (
    weight_table,
    weight_diagnostics,
    explain_prediction,
    calibration_stats,
    plot_calibration,
)
from .encoding import CategoryEncoder
from .priors import SubsetPrior
from .smm import SMM, compare_smm_variants

# HRSMM: experimental hierarchical (reliability-gated) extension of SMM. The
# default SMM is unchanged; HRSMM swaps in parent-centered cell shrinkage.
from .hierarchy import HierarchicalCellConfig
from .gating import ReliabilityGateConfig
from .hr_smm import HRSMM, compare_hrsmm_variants

# Kernel cells (H-SMM-K): every cell's predictive distribution is a kernel density of
# its training responses, pooled toward its parents. Experimental.
from .kernel_smm import KernelSMM

# Historical-observation provenance: the forecast mean as a weighted average of
# training outcomes (also available as SMM.explain_observations).
from .provenance import observation_weights, explain_observations

# scikit-learn-style facade: fit(X, y), predict, predict_interval, score, get_params...
from .estimator import SubsetMixtureRegressor, predictive_scorer

# The scalable pattern-space estimators (many rows, up to 15 features) are
# EXPERIMENTAL and live in their own module:
#     from smm.scalable import StudentHSMM, KernelHSMM

__version__ = "2.0.1"

# Universe-Discovery SMM is EXPERIMENTAL and deactivated from the public API.
# A synthetic evaluation (paper/legacy/universe_discovery_smm.tex, Sec. "Empirical
# assessment") showed it recovers planted high-order structure and compresses the
# model, but does not improve aggregate accuracy over a fixed order-restricted SMM
# or gradient boosting on the regimes tested. The code is retained for research
# under smm/universe_discovery.py; import it directly if you need it:
#     from smm.universe_discovery import UniverseDiscoverySMM, UniverseDiscoveryConfig

__all__ = [
    # scikit-learn-style regressor
    "SubsetMixtureRegressor",
    "predictive_scorer",
    # High-level estimator
    "SMM",
    "compare_smm_variants",
    # Experimental HRSMM extension
    "HRSMM",
    "compare_hrsmm_variants",
    "HierarchicalCellConfig",
    "ReliabilityGateConfig",
    # Experimental kernel cells
    "KernelSMM",
    # Provenance
    "observation_weights",
    "explain_observations",
    # Priors / encoding
    "SubsetPrior",
    "CategoryEncoder",
    "NIGPrior",
    # Core
    "SubsetMaker",
    "SubsetWeightsModel",
    "SubsetDataset",
    "ComponentDataset",
    "order_aware_alpha",
    "subset_mixture_neg_log_posterior",
    "subset_mixture_mse",
    "crossfit_components",
    "SubsetMixturePredictor",
    # Uncertainty
    "compute_posterior_covariance",
    "predict_with_uncertainty",
    "coverage",
    # Diagnostics
    "weight_table",
    "weight_diagnostics",
    "explain_prediction",
    "calibration_stats",
    "plot_calibration",
]
