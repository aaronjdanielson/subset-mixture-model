"""Smoke test for the HRSMM ablation harness (compare_hrsmm_variants)."""
import json

import numpy as np
import pandas as pd

from smm import compare_hrsmm_variants


def _data(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"a": rng.integers(0, 4, n), "b": rng.integers(0, 4, n),
                       "c": rng.integers(0, 3, n)})
    df["y"] = (1.5 * (df.a == 0) + 2.0 * ((df.a == 1) & (df.b == 2))
               + 3.0 * ((df.a == 3) & (df.b == 3) & (df.c == 2)) + rng.normal(0, 1, n))
    return df


def test_compare_hrsmm_variants_smoke():
    df = _data(); tr, va, te = df.iloc[:700], df.iloc[700:950], df.iloc[950:]
    out = compare_hrsmm_variants(tr, te, ["a", "b", "c"], "y", val_df=va,
                                 max_order=3, laplace=False, epochs=120, seed=0)
    # all five variants present, one row each
    assert list(out.method) == ["smm", "hierarchy_only", "gate_only", "full", "full_gatev2"]
    for col in ["RMSE", "NLL", "CRPS", "Cov95", "IS95", "Width", "N_eff",
                "hierarchy_enabled", "gate_enabled", "gate_v2", "order_mass",
                "gate_coefficients", "order_gamma"]:
        assert col in out.columns
    assert np.isfinite(out[["RMSE", "NLL", "CRPS"]].to_numpy()).all()

    # flags line up with the ladder
    row = out.set_index("method")
    assert not row.loc["smm", "hierarchy_enabled"] and not row.loc["smm", "gate_enabled"]
    assert row.loc["hierarchy_only", "hierarchy_enabled"] and not row.loc["hierarchy_only", "gate_enabled"]
    assert row.loc["gate_only", "gate_enabled"] and not row.loc["gate_only", "hierarchy_enabled"]
    assert row.loc["full", "gate_enabled"] and not row.loc["full", "gate_v2"]
    assert row.loc["full_gatev2", "gate_v2"]

    # gated variants expose valid gate coefficients; SMM does not
    assert row.loc["smm", "gate_coefficients"] == ""
    coeffs = json.loads(row.loc["full_gatev2", "gate_coefficients"])
    assert "beta_parent_disagreement" in coeffs
    assert coeffs["beta_parent_disagreement"] >= -1e-9          # sign-constrained positive
    assert json.loads(row.loc["full_gatev2", "order_mass"])     # non-empty dict
