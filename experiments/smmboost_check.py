"""
Go/no-go check for a second paper: does SMMBoost beat tuned baselines on Ames Housing
with fourteen categorical features under the H-SMM paper's protocol?

Protocol (identical to experiments/hsmm_hd.py, whose results it is compared against):
  - the same ten random 70/15/15 splits (hsmm_hd.splits(seed));
  - CRPS (primary), LS = log probability of the recorded whole-dollar price, RMSE, Cov95;
  - comparators read from manifest stem hsmm_hd (Linear, Bayesian ridge, and LightGBM,
    CatBoost, NGBoost tuned by validation CRPS; H-SMM k = 1, 2, 3).

SMMBoost (legacy Extension IV, paper/legacy/smm_performance_extensions.tex):
  f_B = ybar + lr * sum_b h_b, each h_b a cross-fitted order-k SMM fitted to stage-b
  residuals on the training split (cached-partition implementation,
  experiments/fast_smmboost.py, validated equal to the stock loop); stages chosen by
  early stopping on validation residual RMSE (lr = 0.2, patience 8, at most 200 stages).
  Heads, both fitted to validation residuals y - f_B:
    smm    exact residual-cell Student-t mixture (order-2 SMM), Y | x = f_B(x) + eps
    gauss  global Gaussian with the validation residual standard deviation
  Base order k in {1, 2}; k = 2 with the smm head is the pre-specified primary arm.

Decision rule (fixed before running): the primary arm must have a lower mean test CRPS
than the strongest comparator (lowest mean CRPS in hsmm_hd outside the SMM family) and
be lower in a majority of the ten splits.

Usage
  python experiments/smmboost_check.py run [--workers 12]   -> results/tables/smmboost_check/
  python experiments/smmboost_check.py report               -> manifest stem smmboost_check + summary
"""

import sys
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tables" / "smmboost_check"
SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]
BASE_K = (1, 2)
LR, PATIENCE, MAX_STAGES = 0.2, 8, 200


def boost(tr, va, te, cats, tgt, k, seed):
    """Stagewise SMM boosting of the mean; returns f_va, f_te at the best stage."""
    import numpy as np
    from experiments.fast_smmboost import CachedPartition
    part = CachedPartition(tr, va, te, cats, tgt, max_order=k, seed=seed)
    y, yva = tr[tgt].to_numpy(float), va[tgt].to_numpy(float)
    mu0 = float(y.mean())
    f_tr, f_va, f_te = (np.full(len(d), mu0) for d in (tr, va, te))
    best, bad, stage = (np.inf, f_va.copy(), f_te.copy(), 0), 0, 0
    for stage in range(1, MAX_STAGES + 1):
        d_tr, d_va, d_te = part.fit_stage(y - f_tr)
        f_tr, f_va, f_te = f_tr + LR * d_tr, f_va + LR * d_va, f_te + LR * d_te
        vr = float(np.sqrt(np.mean((yva - f_va) ** 2)))
        if vr < best[0] - 1e-6:
            best, bad = (vr, f_va.copy(), f_te.copy(), stage), 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break
    return best[1], best[2], best[3], stage


def job(seed, k):
    import experiments.ompfix  # noqa: F401
    import numpy as np
    from smm import SMM
    from experiments import metrics as M
    from experiments.hsmm_hd import splits, bins_for, CATS, TGT
    tr, va, te = splits(seed)
    y_va, y = va[TGT].to_numpy(float), te[TGT].to_numpy(float)
    lo, hi = bins_for(y)
    t0 = time.perf_counter()
    f_va, f_te, best_stage, stages_run = boost(tr, va, te, CATS, TGT, k, seed)
    t_boost = time.perf_counter() - t0
    e_va, e_te = y_va - f_va, y - f_te
    meta = dict(seed=seed, k=k, best_stage=best_stage, stages_run=stages_run,
                hit_cap=bool(best_stage == MAX_STAGES), boost_seconds=t_boost)
    rows = []

    # exact residual-cell Student-t head, scored in residual space (CRPS, LS, coverage
    # and RMSE are all invariant to the shift by f_B)
    va_r, te_r = va.copy(), te.copy()
    va_r[TGT], te_r[TGT] = e_va, e_te
    rsmm = SMM(CATS, TGT, max_order=2, laplace=False, cross_fit=True,
               epochs=200, seed=seed).fit(va_r)
    pred = M.Predictive(mean=rsmm.predict(te_r), kind=M.KIND_MIXTURE, smm=rsmm, df=te_r)
    rows.append(dict(method="SMMBoost", head="smm", **meta,
                     fit_seconds=time.perf_counter() - t0,
                     **M.score(pred, e_te, bins=(lo - f_te, hi - f_te))))

    # global Gaussian head (reference)
    sig = float(np.std(e_va)) or 1e-3
    pred = M.Predictive(mean=f_te, std=np.full(len(te), sig), kind=M.KIND_RESIDUAL)
    rows.append(dict(method="SMMBoost", head="gauss", **meta,
                     fit_seconds=time.perf_counter() - t0,
                     **M.score(pred, y, bins=(lo, hi))))
    return rows


def run(workers):
    import pandas as pd
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, k) for k in BASE_K for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, s, k): (s, k) for s, k in jobs}
        for f in as_completed(futs):
            s, k = futs[f]
            rows = f.result()
            pd.DataFrame(rows).to_csv(OUT / f"s{s}_k{k}.csv", index=False)
            r = rows[0]
            print(f"seed={s} k={k} stages={r['best_stage']}/{r['stages_run']} "
                  f"{r['boost_seconds']:.0f}s  " + "  ".join(
                      f"{x['head']}: CRPS={x['CRPS']:.4f} LS={x['LS']:.3f} "
                      f"RMSE={x['RMSE']:.4f} Cov95={x['Cov95']:.3f}" for x in rows), flush=True)


def report():
    import numpy as np
    import pandas as pd
    from scipy.stats import wilcoxon
    from experiments import manifest as Man
    sb = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*.csv"))], ignore_index=True)
    Man.write_table(sb, "smmboost_check")
    sb["key"] = "SMMBoost k=" + sb.k.astype(str) + " (" + sb["head"] + ")"
    hd = Man.read_table("hsmm_hd")
    hd["key"] = np.where(hd.method.isin(["H-SMM", "SMM-global"]),
                         hd.method + " k=" + hd.k.astype("Int64").astype(str), hd.method)
    cols = ["RMSE", "CRPS", "LS", "Cov95"]
    allr = pd.concat([sb[["seed", "key"] + cols], hd[["seed", "key"] + cols]], ignore_index=True)
    tab = allr.groupby("key")[cols].mean().sort_values("CRPS")
    print(f"\n14-feature Ames, {allr.seed.nunique()} splits, mean over splits (sorted by CRPS)")
    print(tab.round(4).to_string())

    st = sb.groupby("key")[["best_stage", "boost_seconds"]].agg(["median", "max"])
    print("\nSMMBoost stages / seconds:\n" + st.round(1).to_string())
    print("runs that hit the stage cap:", int(sb.hit_cap.sum()))

    others = tab.drop(index=[k for k in tab.index if "SMM" in k])
    best = others.CRPS.idxmin()
    piv = allr.pivot_table(index="seed", columns="key", values="CRPS")
    print(f"\nStrongest comparator by mean CRPS: {best} ({others.CRPS.min():.4f})")
    for arm in sorted(k for k in tab.index if k.startswith("SMMBoost")):
        rows = []
        for comp in [best] + [c for c in ("Linear", "CatBoost", "H-SMM k=3") if c != best]:
            d = piv[arm] - piv[comp]
            p = wilcoxon(d).pvalue if (d != 0).any() else 1.0
            rows.append(f"vs {comp}: {100 * (d / piv[comp]).mean():+.1f}% "
                        f"({int((d < 0).sum())}/{len(d)} splits, Wilcoxon p={p:.3f})")
        print(f"  {arm}:  " + ";  ".join(rows))
    prim = "SMMBoost k=2 (smm)"
    d = piv[prim] - piv[best]
    go = bool(d.mean() < 0 and (d < 0).sum() > len(d) / 2)
    print(f"\nDecision rule (primary arm {prim} vs {best}): {'GO' if go else 'NO-GO'}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
    else:
        report()
