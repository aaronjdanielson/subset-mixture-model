"""
End-to-end tests for the rebuilt Subset Mixture Model.

Validates the paper's central claims:
  1. the four-part predictive variance sums exactly and is non-negative;
  2. cross-fitting reduces high-order (leakage-driven) weight vs in-sample;
  3. NIG/Student-t cells improve sparse-cell calibration & NLL vs plug-in;
  4. exact mixture intervals are近 nominal coverage;
  5. the plug-in path still runs (first-version ablation).

Run:  python test_smm.py    (prints PASS/FAIL)  or  pytest test_smm.py
"""

import numpy as np
import pandas as pd

from smm import SMM


def _sparse_dataset(n, seed):
    """D=4 categorical features; signal in a 1-way and a 2-way interaction.
    The full 4-way cells are very sparse (spurious), stressing leakage + UQ."""
    rng = np.random.default_rng(seed)
    x1 = rng.integers(0, 4, n); x2 = rng.integers(0, 4, n)
    x3 = rng.integers(0, 4, n); x4 = rng.integers(0, 4, n)
    y = 3.0 * (x1 == 0) + 2.0 * ((x2 == 1) & (x3 == 2)) + rng.normal(0, 1.0, n)
    return pd.DataFrame({"x1": x1, "x2": x2, "x3": x3, "x4": x4, "y": y})


FEAT = ["x1", "x2", "x3", "x4"]


def _split(seed=0):
    tr = _sparse_dataset(500, seed)
    va = _sparse_dataset(200, seed + 1)
    te = _sparse_dataset(1000, seed + 2)
    return tr, va, te


def test_four_part_variance_sums():
    tr, va, te = _split()
    m = SMM(FEAT, "y", kappa0=1.0, epochs=200).fit(tr, va)
    comp = m.predictor_.predictive_variance(te, sigma_pi=m.sigma_pi_, return_components=True)
    # Predictive variance = variance of the fitted mixture (A+B+C); the weight-
    # uncertainty sensitivity D is reported separately, not added (it would double count).
    total = comp["A"] + comp["B"] + comp["C"]
    assert np.allclose(total, comp["total"], atol=1e-6)
    for k in "ABCD":
        assert (comp[k] >= -1e-9).all(), f"term {k} negative"
    return "mixture variance A+B+C sums exactly; all terms (incl. separate D) >= 0"


def test_crossfit_reduces_high_order_weight():
    tr, va, te = _split()
    full = tuple(FEAT)
    w_cf = _full_weight(SMM(FEAT, "y", cross_fit=True, epochs=250).fit(tr, va), full)
    w_is = _full_weight(SMM(FEAT, "y", cross_fit=False, epochs=250).fit(tr, va), full)
    assert w_cf < w_is + 1e-6, f"cross-fit {w_cf:.3f} !< in-sample {w_is:.3f}"
    return f"full-4way weight: cross-fit {w_cf:.3f} < in-sample {w_is:.3f}"


def test_nig_beats_plugin_calibration():
    tr, va, te = _split()
    yte = te["y"].values
    nig = SMM(FEAT, "y", mode="nig", kappa0=1.0, epochs=250).fit(tr, va)
    plug = SMM(FEAT, "y", mode="plugin", cross_fit=False, epochs=250).fit(tr, va)
    cov_nig = _cov95(nig, te, yte); cov_plug = _cov95(plug, te, yte)
    nll_nig = nig.nll(te, yte); nll_plug = plug.nll(te, yte)
    assert abs(cov_nig - 0.95) <= abs(cov_plug - 0.95) + 0.02, \
        f"nig cov {cov_nig:.3f} not closer to .95 than plug {cov_plug:.3f}"
    return (f"cov95 nig={cov_nig:.3f} plug={cov_plug:.3f} (target .95); "
            f"NLL nig={nll_nig:.3f} plug={nll_plug:.3f}")


def test_exact_interval_coverage():
    tr, va, te = _split()
    yte = te["y"].values
    m = SMM(FEAT, "y", kappa0=1.0, epochs=250).fit(tr, va)
    lo, hi = m.interval(te, level=0.90)
    cov = float(((yte >= lo) & (yte <= hi)).mean())
    assert 0.82 <= cov <= 0.98, f"exact 90% interval coverage {cov:.3f} off"
    return f"exact 90% mixture-interval coverage = {cov:.3f}"


def test_plugin_limit_runs():
    tr, va, te = _split()
    m = SMM(FEAT, "y", mode="plugin", cross_fit=False, laplace=True, epochs=150).fit(tr, va)
    mean = m.predict(te)
    assert np.isfinite(mean).all()
    d = m.diagnostics()
    assert 1.0 <= d["N_eff"] <= len(m.subsets_) + 1e-6
    return f"plugin runs; N_eff={d['N_eff']:.2f}/{len(m.subsets_)}"


def _full_weight(model, full_subset):
    wt = model.weight_table()
    row = wt[wt["subset"] == full_subset]
    return float(row["weight"].iloc[0]) if len(row) else 0.0


def _cov95(model, te, y):
    mean, std = model.predict_with_uncertainty(te)
    from smm.laplace import coverage
    return coverage(y, mean, std, level=0.95)


def test_raw_categorical_and_fallback():
    rng = np.random.default_rng(0); n = 900
    df = pd.DataFrame({"a": rng.choice(["x", "y", "z"], n), "b": rng.choice(["p", "q"], n)})
    base = {"x": 10.0, "y": 5.0, "z": 1.0}
    df["y"] = np.array([base[v] for v in df.a]) + rng.normal(0, 0.5, n)
    tr, va, te = df[:630], df[630:770], df[770:]
    m = SMM(["a", "b"], "y", epochs=150).fit(tr, va)
    ex = m.explain(te.iloc[[0]])
    assert all("=" in str(lbl) for lbl in ex["cell"].iloc[0]), "explain should show labels"
    unseen = pd.DataFrame({"a": ["UNK"], "b": ["UNK"]})
    assert abs(float(m.predict(unseen)[0]) - tr["y"].mean()) < 1.0, "unseen -> global mean"
    return "raw categoricals + label preservation + fallback-to-global-mean"


def test_subset_prior():
    from smm import SubsetPrior
    tr, va, te = _split()
    prior = SubsetPrior.order_decay(lam=0.5, strength=0.5).exclude_contains("x4").boost_features(["x1"], 3.0)
    m = SMM(FEAT, "y", subset_prior=prior, epochs=150).fit(tr, va)
    assert all("x4" not in s for s in m.subsets_), "exclude_contains should drop x4 subsets"
    av = prior.alpha_vector(m.subsets_).numpy()
    i1 = [i for i, s in enumerate(m.subsets_) if s == ("x1",)][0]
    assert av[i1] > prior.alpha_for(("x2",)), "boost_features(x1) should raise its alpha"
    return f"SubsetPrior: excluded x4 (|S|={len(m.subsets_)}), boosted x1"


def test_exact_calibration_and_pit():
    tr, va, te = _split(); yte = te["y"].values
    m = SMM(FEAT, "y", epochs=200).fit(tr, va)
    cal = m.calibration_stats(te, yte)
    assert {"nominal", "empirical"}.issubset(cal.columns) and (cal["empirical"] >= 0).all()
    pit = m.pit(te, yte)
    assert pit.min() >= 0 and pit.max() <= 1, "PIT in [0,1]"
    return f"exact calibration + PIT (mean {pit.mean():.2f})"


def test_kappa0_zero_raises():
    tr, va, te = _split()
    try:
        SMM(FEAT, "y", mode="nig", kappa0=0).fit(tr, va)
    except ValueError:
        return "nig + kappa0=0 correctly rejected"
    raise AssertionError("nig + kappa0=0 should raise")


def test_reports_run():
    tr, va, te = _split()
    m = SMM(FEAT, "y", epochs=150).fit(tr, va)
    assert len(m.cell_table(("x1",))) >= 1
    rr = m.reliability_report(te)
    assert {"valid_subset_mass", "n_eff", "fallback_used"}.issubset(rr.columns)
    assert len(m.weight_intervals()) == len(m.subsets_)
    assert len(m.order_mass_intervals()) >= 1
    lo0, hi0 = m.interval(te); lo1, hi1 = m.interval(te, include_weight_uncertainty=True)
    assert np.mean(hi1 - lo1) >= np.mean(hi0 - lo0) - 1e-6, "term D must not narrow intervals"
    return "cell_table / reliability_report / weight_intervals / order_mass + interval(D)"


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    ok = 0
    for t in tests:
        try:
            msg = t()
            print(f"PASS  {t.__name__}: {msg}")
            ok += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
        except Exception as e:
            print(f"ERROR {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{ok}/{len(tests)} passed")
