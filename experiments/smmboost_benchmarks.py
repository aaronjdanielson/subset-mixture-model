"""SMMBoost on the six low-D benchmarks: does the additive operator help where the
convex mixture is already the right one?

The mixture--additive boundary story predicts that additive boosting should pay off
only when the data is largely additive (the D=14 ames_hd regime). On the low-D
benchmarks, where a few interactions dominate and the Hierarchical SMM (convex
mixture) already beats gradient boosting on NLL, additive boosting should match or
trail the mixture -- confirming that one matches the operator to the structure.

This runs SMMBoost (exact residual-cell Student-t head, Extension IV) with order-1
and order-2 base learners, 5 seeds, identical splits/metrics to hrsmm_multiseed, and
prints it beside the Hierarchical SMM (hierarchy_only) and the best competitor.

Scoring: the residual SMM's exact-mixture predictive is scored against test residuals
eps = y - f_B; NLL/CRPS/coverage are shift-invariant, so these equal the y-scale
metrics, and RMSE(eps, m_res) = RMSE(y, f_B + m_res) is the predictive-mean RMSE.

Writes results_manifest/smmboost_benchmarks.(parquet|csv).
Run:  python experiments/smmboost_benchmarks.py    (long; background)
"""
import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch)
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man
from experiments.fast_smmboost import fast_boost_mean

SEEDS = [42, 7, 13, 99, 2024]
BASE_ORDERS = [1, 2]
# `--fast` swaps the stock per-stage refit for the cached-partition equivalent
# (experiments/fast_smmboost.py); numerically identical to reported precision
# (see experiments/validate_fast_smmboost.py), ~1.3-3x faster.
FAST = "--fast" in sys.argv


def boost_mean(tr, va, te, cat, tgt, base_k, n_stages=60, lr=0.2, patience=8, seed=0):
    """Stagewise additive SMM boosting of the mean; early-stop on val residual RMSE."""
    y = tr[tgt].to_numpy(float); yva = va[tgt].to_numpy(float)
    mu0 = float(y.mean())
    f_tr = np.full(len(tr), mu0); f_va = np.full(len(va), mu0); f_te = np.full(len(te), mu0)
    best = (np.inf, f_va.copy(), f_te.copy()); bad = 0
    for _ in range(n_stages):
        st = tr.copy(); st[tgt] = y - f_tr
        m = SMM(cat, tgt, max_order=base_k, laplace=False, cross_fit=True,
                epochs=120, seed=seed).fit(st)
        f_tr += lr * m.predict(tr); f_va += lr * m.predict(va); f_te += lr * m.predict(te)
        vr = float(np.sqrt(np.mean((yva - f_va) ** 2)))
        if vr < best[0] - 1e-6:
            best = (vr, f_va.copy(), f_te.copy()); bad = 0
        else:
            bad += 1
            if bad >= patience:
                break
    return best[1], best[2]                      # f_va_best, f_te_best


def run_dataset_seed(name, seed):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y_va = va[tgt].to_numpy(float); y_te = te[tgt].to_numpy(float)
    rows = []
    _boost = fast_boost_mean if FAST else boost_mean
    for base_k in BASE_ORDERS:
        f_va, f_te = _boost(tr, va, te, cat, tgt, base_k, seed=seed)
        eps_va = y_va - f_va; eps_te = y_te - f_te
        # exact residual-cell Student-t head (paper-consistent)
        va_r = va.copy(); va_r[tgt] = eps_va
        te_r = te.copy(); te_r[tgt] = eps_te
        rsmm = SMM(cat, tgt, max_order=min(2, len(cat)), laplace=False,
                   cross_fit=True, epochs=200, seed=seed).fit(va_r)
        pred = M.Predictive(mean=rsmm.predict(te_r), kind=M.KIND_MIXTURE, smm=rsmm, df=te_r)
        sc = M.score(pred, eps_te)                # shift-invariant -> y-scale metrics
        pit = rsmm.pit(te_r, eps_te)
        rows.append(dict(dataset=name, seed=seed, method=f"SMMBoost-k{base_k}",
                         base_order=base_k, PIT_mean=float(np.mean(pit)),
                         PIT_std=float(np.std(pit)),
                         **{k: v for k, v in sc.items() if k != "kind"}))
    return rows


def _ref_table():
    """Hierarchical SMM (hierarchy_only) + best competitor per dataset, from manifest."""
    abl = pd.read_parquet(Man.MANIFEST / "hrsmm_ablation.parquet")
    hsmm = (abl[abl.method == "hierarchy_only"].groupby("dataset")[["NLL", "RMSE"]].mean())
    ms = pd.read_parquet(Man.MANIFEST / "hrsmm_multiseed.parquet")
    comp = ms[~ms.method.isin(["SMM", "HRSMM", "GlobalMean"])]
    best = comp.loc[comp.groupby(["dataset"])["NLL"].idxmin()] if False else None
    # best competitor by mean NLL per dataset
    cmean = comp.groupby(["dataset", "method"])["NLL"].mean().reset_index()
    idx = cmean.groupby("dataset")["NLL"].idxmin()
    bestc = cmean.loc[idx].set_index("dataset")
    return hsmm, bestc


def main():
    all_rows = []
    for name in D.DATASETS:
        if not D.available(name):
            print(f"skip {name}: no data"); continue
        for seed in SEEDS:
            all_rows += run_dataset_seed(name, seed)
        sub = pd.DataFrame([r for r in all_rows if r["dataset"] == name])
        g = sub.groupby("method")[["NLL", "RMSE", "Cov95"]].mean()
        print(f"=== {name} ===")
        for meth, r in g.iterrows():
            print(f"  {meth:14s} NLL={r.NLL:+.4f} RMSE={r.RMSE:.4f} Cov95={r.Cov95:.3f}", flush=True)

    df = pd.DataFrame(all_rows)
    Man.append_table(df, "smmboost_benchmarks", keys=["dataset", "seed", "method"])
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "results" / "tables" / "smmboost_benchmarks.csv", index=False)

    # comparison printout
    hsmm, bestc = _ref_table()
    print("\n=== SMMBoost vs Hierarchical SMM vs best competitor (mean NLL over 5 seeds) ===")
    print(f"  {'dataset':20s} {'SMMB-k1':>9s} {'SMMB-k2':>9s} {'H-SMM':>9s} {'bestComp':>9s}  ({'winner'})")
    for name in D.DATASETS:
        if not D.available(name):
            continue
        sub = df[df.dataset == name]
        n1 = sub[sub.method == "SMMBoost-k1"]["NLL"].mean()
        n2 = sub[sub.method == "SMMBoost-k2"]["NLL"].mean()
        nh = hsmm.loc[name, "NLL"] if name in hsmm.index else np.nan
        cand = {"SMMB-k1": n1, "SMMB-k2": n2, "H-SMM": nh}
        if name in bestc.index:
            cand[bestc.loc[name, "method"]] = bestc.loc[name, "NLL"]
        win = min(cand, key=lambda k: cand[k])
        bc = bestc.loc[name, "NLL"] if name in bestc.index else np.nan
        bcm = bestc.loc[name, "method"] if name in bestc.index else "?"
        print(f"  {name:20s} {n1:+9.4f} {n2:+9.4f} {nh:+9.4f} {bc:+9.4f}  (best={win}; comp={bcm})")


if __name__ == "__main__":
    main()
