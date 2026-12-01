"""
Cross-fitted (out-of-fold) component statistics for leakage-free weight learning.

Each subset cell mean is a multiway target encoding of the response, so scoring a
training point under its own in-sample cell leaks the target (Proposition
"In-sample optimism and cross-fitting" in the paper). We remove this by K-fold
cross-fitting: for each fold, cell statistics are built from the other K-1 folds
and used to score the held-out fold. The resulting per-row component parameters
are what the weight optimizer trains on. Cells for prediction are refit on the
full training set (the returned `full_maker`).
"""

import numpy as np
import torch

from .subset_maker import SubsetMaker


def make_folds(n: int, K: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    return np.array_split(rng.permutation(n), K)


def fallback_tuple(maker: SubsetMaker):
    """Prior-predictive (loc, scale2, df) for rows whose cells are all unseen."""
    fb = maker._fallback
    return (float(fb["loc"][0]), float(fb["scale2"][0]), float(fb["df"][0]))


def crossfit_components(
    df,
    subset_features: list,
    target: list,
    K: int = 5,
    seed: int = 0,
    mode: str = "nig",
    kappa0: float = 1.0,
    a0: float = 2.0,
    max_order=None,
    subset_filter=None,
    maker_class=SubsetMaker,
    maker_kwargs=None,
):
    """
    Compute out-of-fold Student-t component parameters for every training row.

    Returns a dict:
        loc, scale2, df, mask : [N, |S|] tensors (out-of-fold, row order = df)
        y                     : [N] tensor of targets
        subsets               : list of subset tuples (weight-vector order)
        full_maker            : maker refit on all rows (for prediction)
        fallback              : ([N], [N], [N]) per-row out-of-fold prior-predictive
                                (loc0, scale2_0, df0), from each row's training fold
        n, e_sigma2, var_mu   : [N, |S|] out-of-fold cell support / variance terms
        orders                : [|S|] interaction order per subset
        global_var            : global target variance
    The last four are additive (ignored by the default SMM); they feed the
    reliability gate and HRSMM diagnostics.

    `maker_class` (default `SubsetMaker`) plus `maker_kwargs` let a sibling maker
    such as `HierarchicalSubsetMaker` be swapped in without changing this pipeline.
    Every outcome-derived quantity used to score a held-out row -- cell statistics,
    hierarchical parents, the empirical-Bayes prior (global mean / variance) and the
    all-unseen fallback -- is estimated from that row's training folds only, so a
    row's own outcome never enters its out-of-fold components. The final predictor
    (`full_maker`) is refit on all training rows.
    """
    df = df.reset_index(drop=True)
    n = len(df)
    mk = dict(maker_kwargs or {})

    full = maker_class(
        df, subset_features, target,
        mode=mode, kappa0=kappa0, a0=a0, max_order=max_order, subset_filter=subset_filter, **mk,
    )
    S = full.n_subsets

    loc = torch.zeros(n, S)
    scale2 = torch.zeros(n, S)
    dfree = torch.zeros(n, S)
    mask = torch.zeros(n, S, dtype=torch.bool)
    e_sigma2 = torch.zeros(n, S)
    var_mu = torch.zeros(n, S)
    ncell = torch.zeros(n, S)
    disagree = torch.zeros(n, S)
    fb_loc = torch.zeros(n)
    fb_s2 = torch.zeros(n)
    fb_df = torch.zeros(n)

    all_idx = np.arange(n)
    for fold in make_folds(n, K, seed):
        train_idx = np.setdiff1d(all_idx, fold)
        # Fold-local empirical-Bayes prior (no `prior=`): the held-out rows' outcomes
        # must not enter the global mean / variance that centers and scales their cells.
        maker = maker_class(
            df.iloc[train_idx], subset_features, target,
            mode=mode, kappa0=kappa0, a0=a0, max_order=max_order, subset_filter=subset_filter, **mk,
        )
        x_held = torch.tensor(df.iloc[fold][subset_features].to_numpy())
        comp = maker.batch_components(x_held)
        fidx = torch.as_tensor(fold, dtype=torch.long)
        fb_loc[fidx], fb_s2[fidx], fb_df[fidx] = fallback_tuple(maker)
        loc[fidx] = comp["loc"]
        scale2[fidx] = comp["scale2"]
        dfree[fidx] = comp["df"]
        mask[fidx] = comp["mask"]
        e_sigma2[fidx] = comp["e_sigma2"]
        var_mu[fidx] = comp["var_mu"]
        ncell[fidx] = comp["n"]
        if "disagreement" in comp:
            disagree[fidx] = comp["disagreement"]

    y = torch.tensor(df[target[0]].to_numpy(dtype=np.float32))
    orders = torch.tensor([len(s) for s in full.subsets], dtype=torch.float32)
    return {
        "loc": loc, "scale2": scale2, "df": dfree, "mask": mask, "y": y,
        "subsets": full.subsets, "full_maker": full,
        "fallback": (fb_loc, fb_s2, fb_df),
        "n": ncell, "e_sigma2": e_sigma2, "var_mu": var_mu, "disagreement": disagree,
        "orders": orders, "global_var": float(getattr(full, "fallback_var", 1.0)),
    }
