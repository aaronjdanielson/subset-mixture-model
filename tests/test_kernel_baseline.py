"""The categorical kernel baseline with CRPS-tuned bandwidths (experiments/kernel_baseline.py)."""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
if not (ROOT / "experiments" / "kernel_baseline.py").exists():
    pytest.skip("experiments/ is not part of the source distribution", allow_module_level=True)
sys.path.insert(0, str(ROOT))

from experiments.kernel_baseline import LiRacineCRPS  # noqa: E402


def _data(n, rng):
    X = {c: rng.integers(0, k, n) for c, k in (("a", 3), ("b", 4), ("c", 5))}
    y = 1.0 * X["a"] + 0.5 * (X["b"] == 2) + rng.normal(scale=0.5 + 0.4 * (X["c"] > 2), size=n)
    return pd.DataFrame({**X, "y": y})


def test_crps_tuned_bandwidths_do_not_depend_on_rounding():
    """A relative change of 1e-7 in the responses (float32 rounding) must not move the fit.
    In single precision the optimizer's finite-difference gradient was rounding error, so
    the selected bandwidths, and the paper's scores, differed between machines."""
    rng = np.random.default_rng(0)
    tr, va = _data(300, rng), _data(120, rng)
    fits = []
    for eps in (0.0, 1e-7):
        t = tr.assign(y=tr.y * (1 + eps * rng.standard_normal(len(tr))))
        fits.append(LiRacineCRPS(["a", "b", "c"], "y").fit(t, va))
    a, b = fits
    np.testing.assert_allclose(a.lam_, b.lam_, atol=1e-3)
    np.testing.assert_allclose(list(a.val_crps_.values()), list(b.val_crps_.values()), rtol=1e-6)
