"""Equivalence and speed checks for experiments/scalable_smmboost.py on Ames Housing with
fourteen categorical features (the splits of experiments/hsmm_hd.py).

  equiv   Mean booster with prior="full", every subset and every row against the
          cached-partition booster used in experiments/smmboost_check.py (same folds,
          same cap of 200 stages); residual head against the stock smm.SMM head fitted to
          the same validation residuals. Reports differences and timings.

  approx  Cost of the two approximations (subsets per stage, rows for the weights) over
          the ten splits, default prior="local", full residual head; manifest stem
          smmboost_scaling_approx.

Usage: python experiments/validate_scalable_smmboost.py equiv [seed ...]
       python experiments/validate_scalable_smmboost.py approx [--workers 10]
"""
import sys
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401,E402
import numpy as np  # noqa: E402
from smm import SMM  # noqa: E402
from experiments import metrics as M  # noqa: E402
from experiments.hsmm_hd import splits, bins_for, CATS, TGT  # noqa: E402
from experiments import scalable_smmboost as SB  # noqa: E402
from experiments.smmboost_check import boost as cached_boost  # noqa: E402


def score_head(head, te, e_te, f_te, lo, hi):
    te_r = te.copy(); te_r[TGT] = e_te
    pred = M.Predictive(mean=head.predict(te_r), kind=M.KIND_MIXTURE, smm=head, df=te_r)
    r = M.score(pred, e_te, bins=(lo - f_te, hi - f_te))
    return {k: r[k] for k in ("CRPS", "LS", "NLL", "RMSE", "Cov95")}


def equiv(seed):
    tr, va, te = splits(seed)
    y_va, y = va[TGT].to_numpy(float), te[TGT].to_numpy(float)
    lo, hi = bins_for(y)

    t0 = time.perf_counter()
    f_va0, f_te0, st0, _ = cached_boost(tr, va, te, CATS, TGT, 2, seed)
    t_cached = time.perf_counter() - t0
    r = SB.boost_mean(tr, va, te, CATS, TGT, base_k=2, seed=seed, prior="full")
    print(f"seed {seed}: mean booster  best stage cached={st0} scalable={r['best_stage']}  "
          f"max|df_te|={np.abs(r['f_te'] - f_te0).max():.2e}  "
          f"RMSE {np.sqrt(np.mean((y - f_te0) ** 2)):.5f} vs {np.sqrt(np.mean((y - r['f_te']) ** 2)):.5f}  "
          f"time {t_cached:.0f}s vs {r['seconds']:.0f}s  "
          f"(scalable: " + ", ".join(f"{k} {v:.1f}s" for k, v in r["timing"].items()) + ")", flush=True)

    # residual heads on the cached booster's residuals
    e_va, e_te = y_va - f_va0, y - f_te0
    va_r = va.copy(); va_r[TGT] = e_va
    t0 = time.perf_counter()
    stock = SMM(CATS, TGT, max_order=2, laplace=False, cross_fit=True, epochs=200, seed=seed).fit(va_r)
    t_stock = time.perf_counter() - t0
    t0 = time.perf_counter()
    head = SB.ResidualHead(va, te, CATS, e_va, k=2, seed=seed, prior="local")
    t_head = time.perf_counter() - t0
    a = score_head(stock, te, e_te, f_te0, lo, hi)
    b = score_head(head, te, e_te, f_te0, lo, hi)
    print(f"          residual head  " + "  ".join(f"{k} {a[k]:.5f} vs {b[k]:.5f}" for k in a)
          + f"  max|dpi|={np.abs(stock.weight_vector_.numpy() - head.pi_).max():.2e}"
          + f"  time {t_stock:.1f}s vs {t_head:.1f}s", flush=True)


CONFIGS = {                     # name: (subsets_per_stage, weight_rows); |S| = 105, n_train ~ 2030
    "all": (None, None),
    "sub32": (32, None),
    "sub16": (16, None),
    "rows500": (None, 500),
    "sub32+rows500": (32, 500),
}


def approx_job(seed, name):
    import experiments.ompfix  # noqa: F401
    m, w = CONFIGS[name]
    tr, va, te = splits(seed)
    y_va, y = va[TGT].to_numpy(float), te[TGT].to_numpy(float)
    lo, hi = bins_for(y)
    r = SB.boost_mean(tr, va, te, CATS, TGT, base_k=2, seed=seed, subsets_per_stage=m, weight_rows=w)
    e_va, e_te = y_va - r["f_va"], y - r["f_te"]
    head = SB.ResidualHead(va, te, CATS, e_va, k=2, seed=seed)
    return dict(seed=seed, config=name, best_stage=r["best_stage"], seconds=r["seconds"],
                **score_head(head, te, e_te, r["f_te"], lo, hi))


def approx(workers):
    import pandas as pd
    from concurrent.futures import ProcessPoolExecutor
    from experiments import manifest as Man
    from experiments.smmboost_check import SEEDS
    jobs = [(s, c) for c in CONFIGS for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(approx_job, *zip(*jobs)))
    df = pd.DataFrame(rows)
    Man.write_table(df, "smmboost_scaling_approx")
    hd = Man.read_table("hsmm_hd")
    cat = hd[hd.method == "CatBoost"].set_index("seed").CRPS
    df["vsCat"] = 100 * (df.CRPS / df.seed.map(cat) - 1)
    g = df.groupby("config")
    out = g[["CRPS", "LS", "RMSE", "Cov95", "best_stage", "seconds", "vsCat"]].mean()
    out["wins_vs_Cat"] = g.vsCat.apply(lambda s: f"{int((s < 0).sum())}/{len(s)}")
    print(out.reindex(list(CONFIGS)).round(4).to_string())
    print(f"CatBoost (tuned) mean CRPS {cat.mean():.4f}")


if __name__ == "__main__":
    if sys.argv[1] == "equiv":
        for s in (sys.argv[2:] or ["42", "7"]):
            equiv(int(s))
    elif sys.argv[1] == "approx":
        approx(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 10)
