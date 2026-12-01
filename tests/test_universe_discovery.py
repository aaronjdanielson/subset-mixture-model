"""Universe-Discovery SMM: discovery + unused-cell pruning.

Synthetic data has a low-order signal plus a rare high-order exception cell,
matching the paper's Y = f_{<=k0}(X) + Delta*1{X_s = c*} + eps design, so that
(a) discovery should find the exception and beat the low-order base, and
(b) the pruning layer should recognize and drop unused components.
"""

import numpy as np
import pandas as pd
import pytest

from smm import SMM
from smm.universe_discovery import UniverseDiscoverySMM, UniverseDiscoveryConfig  # experimental


def _data(seed=0, n=2400, D=4):
    rng = np.random.default_rng(seed)
    cols = [f"x{i}" for i in range(D)]
    X = rng.integers(0, 4, size=(n, D))
    df = pd.DataFrame(X, columns=cols)
    y = (2.0 * (df.x0 == 0)
         + 3.0 * ((df.x1 == 1) & (df.x2 == 2))
         + 6.0 * ((df.x0 == 3) & (df.x1 == 3) & (df.x2 == 3))   # rare 3-way exception
         + rng.normal(0, 1, n))
    df["y"] = y
    idx = rng.permutation(n)
    return cols, df.iloc[idx[:1500]].copy(), df.iloc[idx[1500:2000]].copy(), df.iloc[idx[2000:]].copy()


def _rmse(m, te, y):
    return float(np.sqrt(np.mean((m.predict(te) - y) ** 2)))


def _cfg(**kw):
    base = dict(base_order=2, max_order=4, min_support=5, max_exceptions=60)
    base.update(kw)
    return UniverseDiscoveryConfig(**base)


@pytest.fixture(scope="module")
def data():
    return _data()


def test_discovery_beats_low_order_base(data):
    cols, tr, va, te = data
    y = te.y.to_numpy(float)
    m = UniverseDiscoverySMM(cols, "y", discovery=_cfg(), epochs=200, seed=0).fit(tr, va)
    base = SMM(cols, "y", max_order=2, seed=0).fit(tr, va)
    assert _rmse(m, te, y) < _rmse(base, te, y)          # the rare structure is found
    rep = m.discovery_report()
    assert rep["n_components"] == len(m.components_)
    assert rep["n_provisional_components"] >= rep["n_components"]


def test_reports_partition_provisional_universe(data):
    cols, tr, va, te = data
    m = UniverseDiscoverySMM(cols, "y", discovery=_cfg(), epochs=150, seed=0).fit(tr, va)
    pr = m.pruning_report()
    assert pr["n_final"] + pr["n_pruned"] == pr["n_provisional"]
    assert len(m.components_) + len(m.pruned_components_) == len(m.provisional_components_)
    for status in ("active", "pruned", "all"):
        assert isinstance(m.cell_table(status), pd.DataFrame)
    for tbl in (m.component_table(), m.exception_table(), m.active_weight_table()):
        assert isinstance(tbl, pd.DataFrame)
    with pytest.raises(ValueError):
        m.cell_table("nonsense")


def test_unused_pruning_triggers_and_keeps_useful_exception(data):
    cols, tr, va, te = data
    y = te.y.to_numpy(float)
    # Fit once without stage-1 pruning to read the global weights.
    m0 = UniverseDiscoverySMM(cols, "y", discovery=_cfg(prune_unused=False), epochs=200, seed=0).fit(tr, va)
    W = m0.weight_vector_.detach().numpy()
    nonbase = [W[j] for j, s in enumerate(m0.components_)
               if not (s.kind == "subset" and s.source == "base")]
    assert nonbase, "expected some prunable (non-base) components"
    # Floor above the smallest non-base weight prunes at least the least-used one;
    # generous tol so the acceptance gate is about the mechanism, not the margin.
    floor = float(sorted(nonbase)[0]) + 1e-6
    m = UniverseDiscoverySMM(
        cols, "y", discovery=_cfg(prune_weight_floor=floor, backward_drop_tol=1.0),
        epochs=200, seed=0).fit(tr, va)
    pr = m.pruning_report()
    assert pr["n_pruned"] >= 1
    assert "unused_low_weight" in pr["pruned_by_reason"]
    assert len(m.cell_table("pruned")) + len(m.cell_table("active")) == len(m.cell_table("all"))
    # The useful rare exception has a large global weight, so UD still beats base.
    base = SMM(cols, "y", max_order=2, seed=0).fit(tr, va)
    assert _rmse(m, te, y) < _rmse(base, te, y)


def test_backward_deletion_shrinks_universe(data):
    cols, tr, va, te = data
    cfg = _cfg(max_exceptions=25, prune_unused=False, backward_prune=True, backward_drop_tol=0.05)
    m = UniverseDiscoverySMM(cols, "y", discovery=cfg, epochs=150, seed=0).fit(tr, va)
    pr = m.pruning_report()
    assert pr["backward_prune"] is True
    assert pr["n_final"] <= pr["n_provisional"]
    assert all(r["reason"] == "backward_deleted" for r in m.pruning_records_)


def test_prune_unused_false_keeps_all(data):
    cols, tr, va, te = data
    m = UniverseDiscoverySMM(cols, "y", discovery=_cfg(prune_unused=False), epochs=120, seed=0).fit(tr, va)
    assert len(m.pruned_components_) == 0
    assert len(m.components_) == len(m.provisional_components_)


def test_base_subsets_never_pruned(data):
    cols, tr, va, te = data
    # Aggressive floor + generous tol would prune everything unprotected; base stays.
    m = UniverseDiscoverySMM(
        cols, "y", discovery=_cfg(prune_weight_floor=1.0, backward_drop_tol=1e9),
        epochs=120, seed=0).fit(tr, va)
    kinds = {(s.kind, s.source) for s in m.components_}
    assert ("subset", "base") in kinds
    assert all(not (s.kind == "subset" and s.source == "base") for s in m.pruned_components_)
