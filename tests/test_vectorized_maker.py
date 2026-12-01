"""Equivalence guards for the vectorized SubsetMaker / HierarchicalSubsetMaker.

The factorize+bincount `_build_lookup` and the `get_indexer` `batch_components` must
match the reference they replaced: cell params equal a pandas-groupby + NIG reference,
and batch lookups equal a naive per-row dict lookup (with the prior-predictive fallback
for unseen cells). These pin the speedup so future edits can't silently diverge.
"""
import numpy as np
import pandas as pd
import torch

from smm import cells as C
from smm.subset_maker import SubsetMaker
from smm.hierarchy import HierarchicalSubsetMaker, HierarchicalCellConfig


def _df(n=400, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.integers(0, 4, n); b = rng.integers(0, 3, n); c = rng.integers(0, 6, n)
    y = 1.0 + 0.5 * a - 0.3 * b + 0.2 * c + rng.normal(0, 1, n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "y": y.astype(float)})


def test_build_lookup_matches_groupby_reference():
    df = _df()
    mk = SubsetMaker(df, ["a", "b", "c"], ["y"], mode="nig", kappa0=1.0, a0=2.0, max_order=3)
    for subset, entry in mk.lookup.items():
        g = df.groupby(list(subset))["y"].agg(n="count", mean="mean", var="var")
        for key, (loc, sc, dfree, es, vm, n) in entry["cells"].items():
            gk = key if len(subset) > 1 else key[0]
            gn = float(g.loc[gk, "n"]); gmean = float(g.loc[gk, "mean"]); gvar = g.loc[gk, "var"]
            gS = 0.0 if (gn <= 1 or pd.isna(gvar)) else float(gvar) * (gn - 1.0)
            ref = C.student_t_params(np.array([gn]), np.array([gmean]), np.array([gS]), mk.prior)
            assert int(n) == int(gn)
            assert abs(loc - float(ref["loc"][0])) < 1e-6
            assert abs(sc - float(ref["scale2"][0])) < 1e-6
            assert abs(dfree - float(ref["df"][0])) < 1e-6


def test_batch_components_matches_dict_lookup():
    df = _df()
    mk = SubsetMaker(df, ["a", "b", "c"], ["y"], max_order=2)
    q = pd.DataFrame({"a": [0, 1, 3, 9], "b": [0, 2, 1, 9], "c": [0, 4, 2, 9]})  # last row unseen
    out = mk.batch_components(torch.tensor(q.to_numpy()))
    fb = mk._fallback
    for si, (subset, entry) in enumerate(mk.lookup.items()):
        cells = entry["cells"]
        for ri in range(len(q)):
            key = tuple(int(q.iloc[ri][col]) for col in entry["cols"])
            hit = cells.get(key)
            if hit is None:
                assert not bool(out["mask"][ri, si])
                assert abs(float(out["loc"][ri, si]) - float(fb["loc"][0])) < 1e-5
            else:
                assert bool(out["mask"][ri, si])
                assert abs(float(out["loc"][ri, si]) - hit[0]) < 1e-4       # float32 tol
                assert abs(float(out["scale2"][ri, si]) - hit[1]) < 1e-4


def test_hierarchical_disagreement_matches_dict():
    df = _df()
    mk = HierarchicalSubsetMaker(df, ["a", "b", "c"], ["y"], max_order=2,
                                 hierarchy=HierarchicalCellConfig(order_gamma=0.5))
    q = pd.DataFrame({"a": [0, 1, 9], "b": [0, 2, 9], "c": [0, 4, 9]})
    out = mk.batch_components(torch.tensor(q.to_numpy()))
    assert "disagreement" in out
    for si, (subset, entry) in enumerate(mk.lookup.items()):
        dmap = mk._cell_disagreement[subset]
        for ri in range(len(q)):
            key = tuple(int(q.iloc[ri][col]) for col in entry["cols"])
            assert abs(float(out["disagreement"][ri, si]) - dmap.get(key, 0.0)) < 1e-4
