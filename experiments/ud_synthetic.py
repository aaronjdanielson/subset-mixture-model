"""
Tier-1 synthetic evaluation for Universe-Discovery SMM (UD-SMM).

Answers the first two scientific questions before any real-data claim:

  (1) DISCOVERY  -- does UD find a rare high-order exception that fixed low-order
      SMM misses, and does it approach/beat fixed-k SMM and tree competitors?
  (2) COMPRESSION / NEGATIVE CONTROLS -- when there is NO high-order signal
      (pure low-order, pure noise) does UD+pruning collapse back to the base
      rather than hallucinate structure? And can UD recover a no-marginal-signal
      interaction (XOR-style) that singletons cannot see?

Design.  The full factorial grid (D x q x n x order x prob x Delta/sigma) is
~1300 cells and infeasible with ~10 methods x seeds, so we sweep ONE FACTOR AT A
TIME (OFAT) around a base configuration.  Coverage is logged, not silently
capped: every (sweep, level, seed, method) row lands in the manifest.

Data model (rare-exception):
    Y = 2*1{x0=0} + 3*1{x1=1, x2=2}          (low-order base, orders 1 and 2)
        + (Delta/sigma)*sigma*1{X_{s*}=c*}   (rare order-`order` exception)
        + N(0, sigma^2),
with c* = (q-1,...,q-1) on s* = {x0,...,x_{order-1}}, injected at frequency ~prob.

Writes manifest stems ``ud_synth_rare`` and ``ud_synth_negative``.
Run:  python experiments/ud_synthetic.py            (reduced OFAT grid + controls)
      python experiments/ud_synthetic.py --quick    (1 base cell, 1 seed; smoke)
"""

import sys
import time
import pathlib
import argparse

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch on macOS libomp)
from smm import SMM
from smm.universe_discovery import UniverseDiscoverySMM, UniverseDiscoveryConfig  # experimental
experiments.ompfix.pin_torch()
from experiments import baselines as B, metrics as M, manifest as Man

SEEDS = [0, 1, 2]

# Base configuration for the OFAT sweeps (kept modest so a full grid is feasible).
BASE = dict(D=8, q=6, n=3000, order=3, prob=0.02, dsig=3.0)
SWEEPS = {
    "dsig":  [0.5, 1.0, 2.0, 4.0],          # signal strength Delta/sigma
    "prob":  [0.005, 0.01, 0.02, 0.05],     # exception rarity Pr(X_s*=c*)
    "n":     [1000, 3000, 8000],            # sample size
    "order": [3, 4],                        # true interaction order |s*|
    "D":     [6, 8, 10],                    # feature dimension
}
# Method set (fixed-k SMM backbone, UD variants, strongest categorical + a
# probabilistic tree competitor).  best-single-subset / uniform / stacking and
# the full MAPIE set are added in the real-data sweep.
FIXED_K = [1, 2, 3]
UD_VARIANTS = ["noprune", "unused", "backward"]
COMPETITORS = ["CatBoost", "LightGBM", "NGBoost"]


# --------------------------------------------------------------------------- #
# Data generators
# --------------------------------------------------------------------------- #
def _splits(df, seed):
    rng = np.random.default_rng(seed + 777)
    idx = rng.permutation(len(df))
    a, b = int(0.6 * len(df)), int(0.8 * len(df))
    return df.iloc[idx[:a]].copy(), df.iloc[idx[a:b]].copy(), df.iloc[idx[b:]].copy()


def gen_rare_exception(D, q, n, order, prob, dsig, seed, sigma=1.0):
    rng = np.random.default_rng(seed)
    cols = [f"x{i}" for i in range(D)]
    X = rng.integers(0, q, size=(n, D))
    s_idx = list(range(order))
    c_star = [q - 1] * order                      # a distinct high-order cell
    inject = rng.random(n) < prob                 # force ~prob rows into c*
    for j, f in enumerate(s_idx):
        X[inject, f] = c_star[j]
    in_cell = np.all(X[:, s_idx] == np.asarray(c_star), axis=1)
    base = 2.0 * (X[:, 0] == 0) + 3.0 * ((X[:, 1] == 1) & (X[:, 2] == 2))
    y = base + dsig * sigma * in_cell + rng.normal(0, sigma, n)
    df = pd.DataFrame(X, columns=cols); df["y"] = y
    truth = dict(subset=tuple(cols[f] for f in s_idx), cell=tuple(c_star),
                 in_cell_rate=float(in_cell.mean()))
    tr, va, te = _splits(df, seed)
    return cols, "y", tr, va, te, truth


def gen_low_order(D, q, n, seed, sigma=1.0):
    """Negative control: only order<=2 signal, no exception."""
    rng = np.random.default_rng(seed)
    cols = [f"x{i}" for i in range(D)]
    X = rng.integers(0, q, size=(n, D))
    y = 2.0 * (X[:, 0] == 0) + 3.0 * ((X[:, 1] == 1) & (X[:, 2] == 2)) + rng.normal(0, sigma, n)
    df = pd.DataFrame(X, columns=cols); df["y"] = y
    tr, va, te = _splits(df, seed)
    return cols, "y", tr, va, te, None


def gen_xor(D, q, n, seed, sigma=1.0):
    """No-marginal-signal control: Y = 4*1{x0=x1} + noise (a pure interaction)."""
    rng = np.random.default_rng(seed)
    cols = [f"x{i}" for i in range(D)]
    X = rng.integers(0, q, size=(n, D))
    y = 4.0 * (X[:, 0] == X[:, 1]) + rng.normal(0, sigma, n)
    df = pd.DataFrame(X, columns=cols); df["y"] = y
    tr, va, te = _splits(df, seed)
    return cols, "y", tr, va, te, dict(subset=("x0", "x1"), cell=None, in_cell_rate=np.nan)


def gen_noise(D, q, n, seed, sigma=1.0):
    """Pure-noise control: Y = noise (false-discovery sanity check)."""
    rng = np.random.default_rng(seed)
    cols = [f"x{i}" for i in range(D)]
    X = rng.integers(0, q, size=(n, D))
    y = rng.normal(0, sigma, n)
    df = pd.DataFrame(X, columns=cols); df["y"] = y
    tr, va, te = _splits(df, seed)
    return cols, "y", tr, va, te, None


# --------------------------------------------------------------------------- #
# Methods + discovery metrics
# --------------------------------------------------------------------------- #
def _ud_cfg(order, D, **kw):
    base = dict(base_order=2, max_order=min(order + 1, D), min_support=5, max_exceptions=100)
    base.update(kw)
    return UniverseDiscoveryConfig(**base)


def _discovery_metrics(model, truth):
    """Discovery-specific outcomes for a fitted UD model."""
    out = dict(n_components=len(model.components_),
               n_exceptions=int(sum(c.kind == "exception" for c in model.components_)),
               n_pruned=len(getattr(model, "pruned_components_", [])),
               used_base_model=bool(getattr(model, "used_base_model_", False)))
    if truth is None or truth.get("cell") is None:
        out.update(recovered=np.nan, true_rank=np.nan, n_false_exceptions=np.nan)
        return out
    s_star, c_star = tuple(truth["subset"]), tuple(truth["cell"])

    def covers(spec):
        if set(s_star) <= set(spec.subset):
            proj = tuple(spec.cell[spec.subset.index(f)] for f in s_star)
            return proj == c_star
        return False

    active_exc = [c for c in model.components_ if c.kind == "exception"]
    recovered = any(covers(c) for c in active_exc)
    n_false = int(sum(not covers(c) for c in active_exc))
    rank = np.nan
    for i, cand in enumerate(getattr(model, "candidates_", [])):
        if tuple(cand.subset) == s_star and tuple(cand.cell) == c_star:
            rank = i + 1
            break
    out.update(recovered=bool(recovered), true_rank=rank, n_false_exceptions=n_false)
    return out


def _in_cell_mask(te, truth):
    """Test rows inside the true exception cell (where the high-order signal lives)."""
    if truth is None or truth.get("cell") is None:
        return None
    m = np.ones(len(te), bool)
    for f, v in zip(truth["subset"], truth["cell"]):
        m &= (te[f].to_numpy() == v)
    return m


def run_methods(cols, tgt, tr, va, te, truth, order, D, seed):
    y = te[tgt].to_numpy(float)
    mask = _in_cell_mask(te, truth)          # exception subpopulation (or None)
    rows = []

    def emit(method, pred, model=None):
        if pred is None:
            return
        s = M.score(pred, y)
        extra = _discovery_metrics(model, truth) if model is not None else {}
        row = dict(method=method, **{k: s[k] for k in
                   ("RMSE", "MAE", "NLL", "CRPS", "Cov95", "IS95", "Width")}, **extra)
        if mask is not None and mask.any():    # RMSE ON the exception cell (dilution-free)
            mu = np.asarray(pred.mean, float)
            row["in_cell_rmse"] = float(np.sqrt(np.mean((mu[mask] - y[mask]) ** 2)))
            row["in_cell_n"] = int(mask.sum())
        rows.append(row)

    for k in FIXED_K:
        t0 = time.time()
        m = SMM(cols, tgt, max_order=k, seed=seed).fit(tr, va)
        emit(f"SMM-k{k}", M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te))
        rows[-1]["runtime"] = time.time() - t0

    ud_kw = {"noprune": dict(prune_unused=False),
             "unused": dict(prune_unused=True),
             "backward": dict(prune_unused=True, backward_prune=True)}  # tol=0: drop only no-loss comps
    for v in UD_VARIANTS:
        t0 = time.time()
        m = UniverseDiscoverySMM(cols, tgt, discovery=_ud_cfg(order, D, **ud_kw[v]),
                                 epochs=250, seed=seed).fit(tr, va)
        emit(f"UD-{v}", M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te), model=m)
        rows[-1]["runtime"] = time.time() - t0

    for name in COMPETITORS:
        t0 = time.time()
        pred = B.run(name, tr, va, te, cols, tgt)
        emit(name, pred)
        if rows and rows[-1]["method"] == name:
            rows[-1]["runtime"] = time.time() - t0
    return rows


# --------------------------------------------------------------------------- #
# Drivers
# --------------------------------------------------------------------------- #
def run_rare(seeds, quick=False):
    all_rows = []
    grid = [("base", None, BASE)]
    if not quick:
        for factor, levels in SWEEPS.items():
            for lv in levels:
                cfg = dict(BASE); cfg[factor] = lv
                grid.append((factor, lv, cfg))
    # de-duplicate identical configs (base level appears in each sweep)
    seen = set(); uniq = []
    for factor, lv, cfg in grid:
        key = tuple(sorted(cfg.items()))
        tag = (factor, lv)
        if (key, factor) in seen:
            continue
        seen.add((key, factor)); uniq.append((factor, lv, cfg))
    for factor, lv, cfg in uniq:
        for seed in seeds:
            cols, tgt, tr, va, te, truth = gen_rare_exception(seed=seed, **cfg)
            rows = run_methods(cols, tgt, tr, va, te, truth, cfg["order"], cfg["D"], seed)
            for r in rows:
                all_rows.append(dict(sweep=factor, level=lv, seed=seed,
                                     in_cell_rate=truth["in_cell_rate"], **cfg, **r))
            best = min((r for r in rows if r["method"].startswith("UD-")), key=lambda r: r["NLL"], default=None)
            print(f"[rare {factor}={lv} seed{seed}] "
                  f"UD-unused NLL={next((r['NLL'] for r in rows if r['method']=='UD-unused'), float('nan')):.3f} "
                  f"SMM-k2 NLL={next((r['NLL'] for r in rows if r['method']=='SMM-k2'), float('nan')):.3f} "
                  f"CatBoost NLL={next((r['NLL'] for r in rows if r['method']=='CatBoost'), float('nan')):.3f}",
                  flush=True)
    Man.append_table(all_rows, "ud_synth_rare",
                     keys=["sweep", "level", "seed", "method"])
    print(f"wrote {len(all_rows)} rare-exception rows")
    return all_rows


def run_negative(seeds, quick=False):
    controls = {"low_order": gen_low_order, "xor": gen_xor, "noise": gen_noise}
    D, q, n = BASE["D"], BASE["q"], BASE["n"]
    all_rows = []
    for cname, gen in controls.items():
        for seed in seeds:
            cols, tgt, tr, va, te, truth = gen(D, q, n, seed)
            # XOR's true structure is order 2, so search order 2; others base_order 2.
            order = 2
            rows = run_methods(cols, tgt, tr, va, te, truth, order, D, seed)
            for r in rows:
                all_rows.append(dict(control=cname, seed=seed, D=D, q=q, n=n, **r))
            print(f"[neg {cname} seed{seed}] "
                  f"UD-unused NLL={next((r['NLL'] for r in rows if r['method']=='UD-unused'), float('nan')):.3f} "
                  f"n_exc={next((r.get('n_exceptions') for r in rows if r['method']=='UD-unused'), '?')} "
                  f"SMM-k2 NLL={next((r['NLL'] for r in rows if r['method']=='SMM-k2'), float('nan')):.3f}",
                  flush=True)
        if quick:
            break
    Man.append_table(all_rows, "ud_synth_negative", keys=["control", "seed", "method"])
    print(f"wrote {len(all_rows)} negative-control rows")
    return all_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 base cell, 1 seed (smoke)")
    ap.add_argument("--only", choices=["rare", "negative"], default=None)
    args = ap.parse_args()
    seeds = [0] if args.quick else SEEDS
    if args.only in (None, "rare"):
        run_rare(seeds, quick=args.quick)
    if args.only in (None, "negative"):
        run_negative(seeds, quick=args.quick)


if __name__ == "__main__":
    main()
