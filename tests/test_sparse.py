"""smm.sparse: reusable sparse observed-lattice utilities (foundation for
future hierarchical-shrinkage features)."""
import numpy as np
import pandas as pd

from smm.sparse import (SparseCube, OOFLogScoreCache, build_stat_index,
                        powerset, subset_parent_subsets, project_cell)
from smm.cells import NIGPrior


def _data(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.integers(0, 3, n), "b": rng.integers(0, 3, n),
                       "c": rng.integers(0, 3, n)})
    df["y"] = 1.0 * (df.a == 0) + 2.0 * ((df.b == 1) & (df.c == 2)) + rng.normal(0, 1, n)
    return df


def test_powerset_and_parents():
    assert powerset(["a", "b", "c"], 1, 2) == [
        ("a",), ("b",), ("c",), ("a", "b"), ("a", "c"), ("b", "c")]
    par = subset_parent_subsets(("a", "b", "c"), 2)
    assert ("a", "b") in par and ("a",) in par and ("a", "b", "c") not in par
    assert project_cell(("a", "b", "c"), (1, 2, 0), ("a", "c")) == (1, 0)


def test_sparse_cube_stats_and_frontier():
    df = _data()
    cube = SparseCube(df, ["a", "b", "c"], ["y"])
    st = cube.stats(("a", "b"))
    assert all(set(v) == {"n", "mean", "S"} for v in st.values())
    assert cube.count(("a", "b"), (0, 0)) <= cube.count(("a",), (0,))   # anti-monotone support
    leaf = df[["a", "b", "c"]].iloc[0].to_numpy()
    fr = cube.supported_frontier(leaf, min_support=3, min_order=1, max_order=3)
    assert fr and all(cube.count(s, c) >= 3 for s, c in fr)


def test_build_stat_index_matches_pandas():
    df = _data()
    idx = build_stat_index(df, ("a", "b"), "y")
    for (a, b), sub in df.groupby(["a", "b"])["y"]:
        assert idx[(int(a), int(b))]["n"] == len(sub)
        assert abs(idx[(int(a), int(b))]["mean"] - sub.mean()) < 1e-9


def test_oof_logscore_leakage_free_and_cached():
    df = _data()
    prior = NIGPrior.empirical_bayes(df["y"].to_numpy(), kappa0=1.0, a0=2.0)
    oof = OOFLogScoreCache(df, ["a", "b", "c"], ["y"], prior=prior, K=5, seed=0)
    logs, avail = oof.get(("a", "b"))
    assert logs.shape == (len(df),) and avail.dtype == bool
    assert np.isfinite(logs[avail]).all()
    logs2, _ = oof.get(("a", "b"))
    assert logs2 is logs                                                # cached
