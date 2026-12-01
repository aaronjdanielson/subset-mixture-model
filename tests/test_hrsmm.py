"""HRSMM Phase 1: hierarchical parent-centered cell shrinkage."""
import numpy as np
import pandas as pd
import pytest
import torch

from smm import SMM, HRSMM, HierarchicalCellConfig
from smm.hierarchy import HierarchicalSubsetMaker
from smm.subset_maker import SubsetMaker
from smm.cells import student_t_params_from_arrays


def _data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.integers(0, 4, n), "b": rng.integers(0, 4, n),
                       "c": rng.integers(0, 3, n)})
    df["y"] = 1.5 * (df.a == 0) + 2.0 * ((df.a == 1) & (df.b == 2)) + rng.normal(0, 1, n)
    return df


def test_params_from_arrays_limits():
    # n -> 0 : posterior mean collapses to the prior/parent mean m0
    p0 = student_t_params_from_arrays([0.0], [9.9], [0.0], m0=[3.0], kappa0=[1.0], a0=2.0, b0=[1.0])
    assert abs(p0["loc"][0] - 3.0) < 1e-9
    # n -> inf : posterior mean -> raw cell mean ybar
    pn = student_t_params_from_arrays([1e7], [5.0], [0.0], m0=[0.0], kappa0=[1.0], a0=2.0, b0=[1.0])
    assert abs(pn["loc"][0] - 5.0) < 1e-3


def test_order1_equals_global_centered():
    """|s|=1 hierarchical cells are identical to ordinary global-centered SMM cells."""
    df = _data()
    hm = HierarchicalSubsetMaker(df, ["a", "b", "c"], ["y"], max_order=1,
                                 hierarchy=HierarchicalCellConfig(kappa0=1.0, a0=2.0))
    sm = SubsetMaker(df, ["a", "b", "c"], ["y"], mode="nig", kappa0=1.0, a0=2.0, max_order=1)
    X = torch.tensor(df[["a", "b", "c"]].to_numpy())
    ch, cs = hm.batch_components(X), sm.batch_components(X)
    for k in ("loc", "scale2", "df"):
        assert torch.allclose(ch[k], cs[k], atol=1e-6)


def test_higher_order_between_raw_and_parent():
    """Posterior mean is a convex combination of raw cell mean and parent mean."""
    df = _data()
    hm = HierarchicalSubsetMaker(df, ["a", "b", "c"], ["y"], max_order=2,
                                 hierarchy=HierarchicalCellConfig(kappa0=1.0, order_gamma=0.5))
    for s, info in hm.hier_info.items():
        if len(s) < 2:
            continue
        for _cell, (raw, parent, post, _n) in info.items():
            assert (post - raw) * (post - parent) <= 1e-9        # post between raw and parent


def test_shrinkage_equals_kappa_over_kappa_plus_n():
    """Shrinkage toward the parent is exactly kappa/(kappa+n) with order-grown kappa."""
    df = _data()
    cfg = HierarchicalCellConfig(kappa0=1.0, order_gamma=0.5)
    hm = HierarchicalSubsetMaker(df, ["a", "b", "c"], ["y"], max_order=2, hierarchy=cfg)
    kappa2 = cfg.kappa0 * np.exp(cfg.order_gamma * 1)            # order-2 pseudo-count
    checked = 0
    for s, info in hm.hier_info.items():
        if len(s) != 2:
            continue
        for _cell, (raw, parent, post, n) in info.items():
            if abs(parent - raw) < 1e-6:
                continue
            shrink = abs(post - raw) / abs(parent - raw)
            assert abs(shrink - kappa2 / (kappa2 + n)) < 1e-6
            checked += 1
    assert checked > 0


def test_hrsmm_disabled_matches_smm():
    df = _data(); tr, va = df.iloc[:1000], df.iloc[1000:]
    base = SMM(["a", "b", "c"], "y", max_order=2, cross_fit=True, laplace=False, seed=0).fit(tr, va)
    off = HRSMM(["a", "b", "c"], "y", max_order=2, cross_fit=True, laplace=False, seed=0,
                hierarchy=HierarchicalCellConfig(enabled=False)).fit(tr, va)
    assert np.allclose(base.predict(va), off.predict(va), atol=1e-5)


def test_hrsmm_fits_scores_and_reports():
    df = _data(); tr, va, te = df.iloc[:900], df.iloc[900:1200], df.iloc[1200:]
    m = HRSMM(["a", "b", "c"], "y", max_order=3, cross_fit=True, laplace=False, seed=0,
              hierarchy=HierarchicalCellConfig(order_gamma=0.5)).fit(tr, va)
    y = te.y.to_numpy(float)
    assert np.isfinite(m.nll(te, y))
    lo, hi = m.interval(te); assert (lo <= hi + 1e-9).all()
    rep = m.hierarchy_report()
    assert {"subset", "cell", "raw_mean", "parent_mean", "posterior_mean",
            "shrinkage_to_parent"} <= set(rep.columns)
    assert rep["shrinkage_to_parent"].between(-1e-9, 1 + 1e-9).all()
    assert isinstance(m.realized_weight_table(te), pd.DataFrame)
