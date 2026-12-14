"""Validation of smm/scalable.py against the package implementations.

  student <dataset> [seed]  H-SMM: smm.HRSMM over the gamma grid as
                            experiments/hsmm_benchmarks.fit_arm, vs StudentHSMM (exact)
  kernel  <dataset> [seed]  H-SMM-K: smm.kernel_smm.KernelSMM vs KernelHSMM (exact)
  approx  <dataset> [seed]  each class at its exact settings vs the large-data settings
                            (binned CDF / pruned components, subsampled fit and
                            validation rows)

Usage: python experiments/validate_scalable_hsmm.py <mode> <dataset> [seed]
"""
import sys
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401,E402
import numpy as np  # noqa: E402
experiments.ompfix.pin_torch()

from experiments import datasets as D, metrics as M  # noqa: E402
from smm import scalable as SH  # noqa: E402

KEYS = ["RMSE", "NLL", "CRPS", "LS", "Cov95", "Width"]


def setup(name, seed):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    return cat, tgt, tr, va, te, y, D.recorded_interval(name, y), D.recorded_zero(name, y)


def compare(label_a, a, label_b, b):
    print(f"  {'metric':8s} {label_a:>14s} {label_b:>14s} {'|diff|':>10s}")
    for k in KEYS:
        if k in a and k in b:
            print(f"  {k:8s} {a[k]:14.8g} {b[k]:14.8g} {abs(a[k] - b[k]):10.2e}")


def student(name, seed):
    from smm import HRSMM, HierarchicalCellConfig
    cat, tgt, tr, va, te, y, bins, zero = setup(name, seed)
    yva = va[tgt].to_numpy(float)
    t0 = time.perf_counter()
    best, stock_sel = (np.inf, None, None), []
    for g in (0.0, 0.5, 1.0):
        m = HRSMM(cat, tgt, hierarchy=HierarchicalCellConfig(order_gamma=g),
                  **{**D.SMM_DEFAULTS, "laplace": False, "seed": seed}).fit(tr, va)
        v = m.nll(va, yva)
        stock_sel.append(v)
        if v < best[0]:
            best = (v, m, g)
    m, g0 = best[1], best[2]
    a = M.score(M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te), y,
                bins=bins, zero=zero)
    t_stock = time.perf_counter() - t0
    t0 = time.perf_counter()
    s = SH.StudentHSMM(cat, tgt, seed=seed).fit(tr, va)
    b, _ = s.score(te, bins=bins, zero=zero)
    t_new = time.perf_counter() - t0
    print(f"{name} seed {seed}: H-SMM (stock {t_stock:.1f}s, pattern {t_new:.1f}s)")
    print("  validation NLL by gamma: stock " + " ".join(f"{v:.8f}" for v in stock_sel)
          + " | pattern " + " ".join(f"{r['val_nll']:.8f}" for r in s.selection_))
    print(f"  chosen gamma: stock {g0}, pattern {s.gamma_}")
    pos = {tuple(sub): j for j, sub in enumerate(m.subsets_)}
    pi0 = m.weight_vector_.numpy()
    idx = np.array([pos[sub] for sub in s.subsets_])
    print(f"  max |pi diff| = {np.max(np.abs(pi0[idx] - s.pi_)):.2e} "
          f"(max pi {pi0.max():.4f}, |S| = {len(pi0)})")
    compare("HRSMM", a, "StudentHSMM", b)


def kernel(name, seed):
    from smm.kernel_smm import KernelSMM
    cat, tgt, tr, va, te, y, bins, zero = setup(name, seed)
    t0 = time.perf_counter()
    k0 = KernelSMM(cat, tgt, hierarchical=True, seed=seed).fit(tr, va)
    a, _ = k0.score(te, bins=bins, zero=zero)
    t_stock = time.perf_counter() - t0
    t0 = time.perf_counter()
    k1 = SH.KernelHSMM(cat, tgt, seed=seed).fit(tr, va)
    b, _ = k1.score(te, bins=bins, zero=zero)
    t_new = time.perf_counter() - t0
    print(f"{name} seed {seed}: H-SMM-K (stock {t_stock:.1f}s, pattern {t_new:.1f}s)")
    for rule in ("paired", "1se", "min"):
        c0, c1 = k0.choices_[rule], k1.choices_[rule]
        print(f"  {rule:6s}: stock h x{c0['h_mult']} gamma {c0['gamma']} | "
              f"pattern h x{c1['h_mult']} gamma {c1['gamma']}")
    dc = max(abs(r0["val_crps"] - r1["val_crps"]) for r0, r1 in zip(k0.selection_, k1.selection_))
    dn = max(abs(r0["val_nll"] - r1["val_nll"]) for r0, r1 in zip(k0.selection_, k1.selection_))
    print(f"  over the 30 configurations: max |val CRPS diff| {dc:.2e}, max |val NLL diff| {dn:.2e}")
    print(f"  max |pi diff| = {np.max(np.abs(k0.pi_ - k1.pi_)):.2e}; "
          f"density identity max |diff| {k1.density_check_:.1e}")
    compare("KernelSMM", a, "KernelHSMM", b)


def approx(name, seed):
    """Exact fit vs (a) the large-data score approximations, (b) + weights fitted on half
    the training rows, (c) + half the validation rows, (d) both subsamples."""
    cat, tgt, tr, va, te, y, bins, zero = setup(name, seed)
    fit = dict(fit_rows=min(4000, len(tr) // 2))
    val = dict(val_rows=min(4000, len(va) // 2))
    for label, cls, sc in (
            ("H-SMM", SH.StudentHSMM, dict(prune_eps=1e-3, prune_max=1024, gauss_df=1000)),
            ("H-SMM-K", SH.KernelHSMM, dict(exact=False, G=4096))):
        settings = [("exact", {}), ("approx scores", sc), ("+ fit rows", {**sc, **fit}),
                    ("+ val rows", {**sc, **val}), ("+ both", {**sc, **fit, **val})]
        out = []
        for tag, kw in settings:
            t0 = time.perf_counter()
            mdl = cls(cat, tgt, seed=seed, **kw).fit(tr, va)
            met, _ = mdl.score(te, bins=bins, zero=zero)
            out.append((tag, met, time.perf_counter() - t0, mdl))
        print(f"{name} seed {seed}: {label} ({fit}, {val})")
        for tag, met, _, _ in out[1:]:
            compare("exact", out[0][1], tag, met)
            print(f"  CRPS change {100 * (met['CRPS'] / out[0][1]['CRPS'] - 1):+.4f}%")
        print("  seconds: " + ", ".join(f"{t:.1f}" for _, _, t, _ in out))
        if label == "H-SMM":
            print(f"  most components kept after pruning: {getattr(out[1][3], 'max_kept_', 'n/a')}")
        else:
            print("  selected h multiple: " + ", ".join(f"{tag} {m.h_mult_}" for tag, _, _, m in out))


if __name__ == "__main__":
    mode, name = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 42
    {"student": student, "kernel": kernel, "approx": approx}[mode](name, seed)
