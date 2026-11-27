"""Sparse observed subset-cell lattice utilities (reusable, predictor-free).

Machinery for examining the sparse observation structure of subsets of
categorical variables: observed cells and their Gaussian sufficient statistics,
the support frontier of maximal supported projections, subset parent/projection
relations, and out-of-fold Student-t log-scores. Extracted from the experimental
Universe-Discovery layer so it can back future features such as hierarchical
shrinkage of cell means toward supported lower-order parents.
"""

from .cube import (
    Subset,
    Cell,
    SparseCube,
    OOFLogScoreCache,
    powerset,
    subset_parent_subsets,
    project_cell,
    cell_stats_for_subset,
    row_keys,
    build_stat_index,
    student_params_from_stat,
    logpdf_from_stat,
    fold_indices,
)

__all__ = [
    "Subset",
    "Cell",
    "SparseCube",
    "OOFLogScoreCache",
    "powerset",
    "subset_parent_subsets",
    "project_cell",
    "cell_stats_for_subset",
    "row_keys",
    "build_stat_index",
    "student_params_from_stat",
    "logpdf_from_stat",
    "fold_indices",
]
