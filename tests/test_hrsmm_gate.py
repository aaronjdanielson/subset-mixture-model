"""HRSMM Phase 2: reliability-gated local weights."""
import numpy as np
import pandas as pd
import pytest
import torch

from smm import SMM, HRSMM, HierarchicalCellConfig, ReliabilityGateConfig
from smm.gating import (make_reliability_features, ReliabilityGatedWeightsModel,
                        ReliabilityGatedPredictor)


def _data(n=1800, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.integers(0, 4, n), "b": rng.integers(0, 4, n),
                       "c": rng.integers(0, 3, n)})
    df["y"] = 1.5 * (df.a == 0) + 2.0 * ((df.a == 1) & (df.b == 2)) + rng.normal(0, 1, n)
    return df


def test_sign_constrained_monotonicity():
    cfg = ReliabilityGateConfig(enabled=True, constrain_signs=True, use_parent_disagreement=False)
    m = ReliabilityGatedWeightsModel(3, cfg)
    with torch.no_grad():
        m.raw_beta.copy_(torch.ones(3))                          # softplus(1) > 0
    orders = torch.tensor([1., 2., 3.])
    base_n = torch.tensor([[5., 5., 5.]]); base_v = torch.tensor([[0.1, 0.1, 0.1]])
    l0 = m(make_reliability_features(base_n, base_v, orders, 1.0, cfg))
    # more support on subset 0 -> higher local logit
    l_n = m(make_reliability_features(torch.tensor([[50., 5., 5.]]), base_v, orders, 1.0, cfg))
    assert l_n[0, 0] > l0[0, 0]
    # more mean-uncertainty on subset 0 -> lower local logit
    l_v = m(make_reliability_features(base_n, torch.tensor([[10., 0.1, 0.1]]), orders, 1.0, cfg))
    assert l_v[0, 0] < l0[0, 0]
    # higher interaction order -> lower local logit (all else equal, eta=0)
    assert l0[0, 2] < l0[0, 0]


def test_beta_zero_reproduces_global_weights():
    df = _data(); tr, va = df.iloc[:1200], df.iloc[1200:]
    base = SMM(["a", "b", "c"], "y", max_order=2, cross_fit=True, laplace=False, seed=0).fit(tr, va)
    cfg = ReliabilityGateConfig(enabled=True, constrain_signs=False)
    gm = ReliabilityGatedWeightsModel(len(base.subsets_), cfg)
    with torch.no_grad():
        gm.eta.copy_(torch.log(base.weight_vector_ + 1e-12))     # softmax(eta) == base weights
        gm.raw_beta.zero_()                                      # beta = 0 -> no gating
    orders = torch.tensor([len(s) for s in base.subsets_], dtype=torch.float32)
    gv = float(getattr(base.predictor_.subset_maker, "fallback_var", 1.0))
    pred = ReliabilityGatedPredictor(base.predictor_.subset_maker, gm, cfg, gv, orders)
    cg = pred._components(base.encoder_.transform(va))
    cb = base.predictor_._components(base.encoder_.transform(va))
    assert np.allclose(cg["tilde"], cb["tilde"], atol=1e-5)


def test_gated_tilde_sums_to_one():
    df = _data(); tr, va, te = df.iloc[:1000], df.iloc[1000:1300], df.iloc[1300:]
    m = HRSMM(["a", "b", "c"], "y", max_order=3, cross_fit=True, laplace=False, seed=0,
              hierarchy=HierarchicalCellConfig(enabled=False),        # gate only
              gate=ReliabilityGateConfig(enabled=True)).fit(tr, va)
    c = m.predictor_._components(m._prep(te))
    assert np.allclose(c["tilde"].sum(axis=1), 1.0, atol=1e-5)


def test_gated_fits_scores_and_signed_coeffs():
    df = _data(); tr, va, te = df.iloc[:1000], df.iloc[1000:1300], df.iloc[1300:]
    y = te.y.to_numpy(float)
    m = HRSMM(["a", "b", "c"], "y", max_order=3, cross_fit=True, laplace=False, seed=0,
              gate=ReliabilityGateConfig(enabled=True)).fit(tr, va)      # hierarchy + gate
    assert np.isfinite(m.nll(te, y))
    lo, hi = m.interval(te); assert (lo <= hi + 1e-9).all()
    gc = m.gate_coefficients()
    assert isinstance(gc, pd.DataFrame) and len(gc) >= 1
    d = dict(zip(gc.coefficient, gc.value))
    assert d.get("beta_log_n", 0.0) >= -1e-9
    assert d.get("beta_var_mu", 0.0) <= 1e-9
    assert d.get("beta_order", 0.0) <= 1e-9


def test_gate_requires_crossfit():
    df = _data()
    with pytest.raises(ValueError):
        HRSMM(["a", "b", "c"], "y", cross_fit=False,
              gate=ReliabilityGateConfig(enabled=True)).fit(df, df)


# --- Gate v2 --------------------------------------------------------------- #
def test_beta_init_zero_is_near_zero_gate():
    """beta_init=0 (default) starts the gate ~off (not softplus(0)~0.69)."""
    cfg = ReliabilityGateConfig(enabled=True, constrain_signs=True)   # 4 features, all init 0
    m = ReliabilityGatedWeightsModel(5, cfg)
    assert m.betas().detach().abs().max() < 1e-2
    orders = torch.tensor([1., 2., 2., 3., 3.])
    feats = make_reliability_features(torch.rand(4, 5) * 50, torch.rand(4, 5), orders, 1.0,
                                      cfg, disagreement=torch.rand(4, 5))
    assert m(feats).abs().max() < 0.1                                # negligible gate adjustment


def test_parent_disagreement_nonneg_finite():
    df = _data(); tr, va = df.iloc[:1200], df.iloc[1200:]
    m = HRSMM(["a", "b", "c"], "y", max_order=3, cross_fit=True, laplace=False, seed=0,
              gate=ReliabilityGateConfig(enabled=True)).fit(tr, va)   # hierarchy + gate
    X = torch.tensor(m._prep(va)[["a", "b", "c"]].to_numpy())
    d = m.predictor_.subset_maker.batch_components(X)["disagreement"]
    assert torch.isfinite(d).all() and (d >= 0).all() and d.max() > 0


def test_gate_v2_feature_does_not_break_scoring():
    df = _data(); tr, va, te = df.iloc[:1000], df.iloc[1000:1300], df.iloc[1300:]
    y = te.y.to_numpy(float)
    m = HRSMM(["a", "b", "c"], "y", max_order=3, cross_fit=True, laplace=False, seed=0,
              gate=ReliabilityGateConfig(enabled=True, use_parent_disagreement=True)).fit(tr, va)
    assert np.isfinite(m.nll(te, y)) and np.isfinite(m.crps(te, y))
    lo, hi = m.interval(te); assert (lo <= hi + 1e-9).all()
    assert np.isfinite(m.predict(te)).all()
    gc = m.gate_coefficients()
    assert "beta_parent_disagreement" in set(gc.coefficient)
    d = dict(zip(gc.coefficient, gc.value))
    assert d["beta_parent_disagreement"] >= -1e-9                    # sign-constrained positive


def test_gate_disabled_is_global_path():
    df = _data(); tr, va = df.iloc[:1200], df.iloc[1200:]
    m = HRSMM(["a", "b", "c"], "y", max_order=2, cross_fit=True, laplace=False, seed=0,
              gate=ReliabilityGateConfig(enabled=False)).fit(tr, va)
    assert not isinstance(m.predictor_, ReliabilityGatedPredictor)
    assert m.gate_coefficients() is None
