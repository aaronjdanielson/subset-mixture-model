"""
Historical-observation provenance of an SMM forecast.

Every fitted cell location is a convex combination of its own raw mean and the
locations it shrinks toward (the root/grand mean for ordinary SMM; its immediate
parent cells for hierarchical SMM). Unrolling that recursion down to the root,

    a_root = q_0,      a_u = (1 - l_u) q_u + l_u * sum_p omega_up a_p,

where q_u is uniform on the training rows in cell u, l_u = kappa_u / (n_u + kappa_u)
and omega_up are the parent weights, gives each fitted location as a_u^T y. The
forecast mixes the supported cells with weights w_s(x), so

    A(x) = sum_s w_s(x) a_{(s, x_s)},       E_hat[Y | x] = sum_i A_i(x) y_i,

with A(x) >= 0 and sum_i A_i(x) = 1. A(x) is a *realized* decomposition of the
fitted mean: the parent and mixture weights were themselves fitted from the
outcomes, so A_i(x) is not the derivative of the forecast in y_i. It explains the
mean only; intervals come from the full mixture CDF.
"""

import numpy as np
import pandas as pd

from .hierarchy import HierarchicalSubsetMaker
from .subset_maker import SubsetMaker


def observation_weights(model, row_df):
    """A(x) over the training rows of a fitted SMM / HRSMM, for ONE input row.

    Returns (A, info): A is an [n_train] array aligned with the rows of the fitted
    maker's training frame; info holds `y` (training outcomes), `root_mass` (the
    share of A that reaches rows only through the grand mean, i.e. spread uniformly
    over all training rows), `match` ([n_train, D] bool: which features each training
    row shares with x), `features`, and `predicted_mean`.
    """
    mk = model.predictor_.subset_maker
    if type(mk) not in (SubsetMaker, HierarchicalSubsetMaker):
        raise NotImplementedError(f"observation_weights does not support {type(mk).__name__}")
    hier = isinstance(mk, HierarchicalSubsetMaker)
    feats = list(mk.subset_features)
    X = mk.df[feats].to_numpy()
    y = mk.df[mk.target[0]].to_numpy(dtype=float)
    valid = ~np.isnan(y)
    n = len(y)
    q0 = valid / valid.sum()
    xe = model._prep(row_df)[feats].to_numpy()[0]
    pos = {f: j for j, f in enumerate(feats)}

    a = {(): q0}
    r = {(): 1.0}                                    # coefficient on the root (grand mean)
    for subset in sorted(mk.lookup, key=len):
        cols = [pos[f] for f in subset]
        cell = tuple(int(xe[j]) for j in cols)
        hit = mk.lookup[subset]["cells"].get(cell)
        if hit is None:
            continue
        member = valid & np.all(X[:, cols] == np.asarray(cell), axis=1)
        n_u = member.sum()
        if mk.mode == "plugin":
            lam = 0.0
        else:
            kappa = mk.order_kappa(len(subset)) if hier else float(mk.prior.kappa0)
            lam = kappa / (n_u + kappa)
        parents = mk.supported_parents(subset, cell) if (hier and mk.pool_location) else []
        if parents:
            w = np.array([p[3] for p in parents]); w = w / w.sum()
            pa = sum(wi * a[p[0]] for wi, p in zip(w, parents))
            pr = float(sum(wi * r[p[0]] for wi, p in zip(w, parents)))
        else:
            pa, pr = a[()], 1.0
        a[tuple(subset)] = (1.0 - lam) * member / n_u + lam * pa
        r[tuple(subset)] = lam * pr

    c = model.predictor_._components(model._prep(row_df))
    if c["none_valid"][0]:
        A, root = q0.copy(), 1.0
    else:
        A, root = np.zeros(n), 0.0
        for j, s in enumerate(model.subsets_):
            if c["mask"][0, j]:
                A += float(c["tilde"][0, j]) * a[tuple(s)]
                root += float(c["tilde"][0, j]) * r[tuple(s)]
    info = dict(y=y, root_mass=root, match=(X == xe[None, :]), features=feats,
                predicted_mean=float((c["tilde"][0] * c["loc"][0]).sum()))
    return A, info


def explain_observations(model, row_df, group_by="shared_features", baseline=None):
    """Signed contributions of training observations to one forecast.

    contribution_i = A_i(x) (y_i - baseline); they sum exactly to
    forecast - baseline (baseline defaults to the training mean).

    group_by="shared_features" (default) groups training rows by the exact set of
    features they share with x. Each row falls in exactly one group, so group
    contributions add without double counting rows that sit in several overlapping
    cells. group_by=None returns one row per training observation with A_i > 0.
    attrs: baseline, predicted_mean, root_mass, ess (= 1 / sum A_i^2).
    """
    A, info = observation_weights(model, row_df)
    return contribution_table(A, info, group_by=group_by, baseline=baseline)


def contribution_table(A, info, group_by="shared_features", baseline=None):
    """The table of `explain_observations` from observation weights A (summing to one)
    and `info` with keys y, match, features, predicted_mean and root_mass."""
    y = info["y"]
    b = float(np.nanmean(y)) if baseline is None else float(baseline)
    contrib = np.where(A > 0, A * (y - b), 0.0)
    shared = [tuple(f for f, m in zip(info["features"], row) if m) for row in info["match"]]
    per_row = pd.DataFrame({"train_row": np.arange(len(y)), "shared_features": shared,
                            "n_shared": info["match"].sum(axis=1), "y": y, "weight": A,
                            "contribution": contrib})
    if group_by is None:
        out = (per_row[per_row.weight > 0]
               .sort_values("weight", ascending=False).reset_index(drop=True))
    elif group_by == "shared_features":
        out = (per_row.groupby("shared_features", sort=False)
               .agg(n_shared=("n_shared", "first"), rows=("weight", "size"),
                    weight=("weight", "sum"), mean_y=("y", "mean"),
                    contribution=("contribution", "sum"))
               .sort_values("weight", ascending=False).reset_index())
    else:
        raise ValueError("group_by must be 'shared_features' or None")
    out.attrs.update(baseline=b, predicted_mean=info["predicted_mean"],
                     root_mass=info["root_mass"], ess=float(1.0 / np.sum(A ** 2)))
    return out
