"""
Prior ablation: symmetric Dirichlet concentration (alpha0) and order-tilt
(lambda) of the order-aware prior alpha_s = 1 + alpha0 * exp(-lambda |s|).

Reports point/probabilistic metrics plus weight concentration (H, N_eff) to make
the anti-sparsity effect of alpha0 and the low-order bias of lambda explicit and
honest (the paper states the prior encourages diffuse, not sparse, weights).

Writes results_manifest/ablation_alpha.(parquet|csv).
"""

import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM, weight_diagnostics
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man

SEED = 42
# (alpha0, lambda): sweep concentration at lambda=0, then order-tilt at alpha0=0.1
GRID = [(0.01, 0.0), (0.1, 0.0), (0.5, 0.0), (1.0, 0.0), (2.0, 0.0),
        (0.1, 0.5), (0.1, 1.0), (0.1, 2.0)]


def main():
    rows = []
    for name in D.DATASETS:
        if not D.available(name):
            continue
        cat, tgt = D.DATASETS[name]["cat_cols"], D.DATASETS[name]["target"]
        tr, va, te = D.load_splits(name)
        y = te[tgt].values
        for a0, lam in GRID:
            kw = {**D.SMM_DEFAULTS, "mode": "nig", "cross_fit": True,
                  "alpha0": a0, "lam": lam, "seed": SEED}
            m = SMM(cat, tgt, **kw).fit(tr, va)
            d = weight_diagnostics(m.subsets_, m.weight_vector_)
            p = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
            s = M.score(p, y)
            rows.append(dict(dataset=name, alpha0=a0, lam=lam,
                             H=d["H"], N_eff=d["N_eff"], HHI=d["HHI"], **s))
            print(f"{name:20s} a0={a0:<4} lam={lam:<3} "
                  f"RMSE={s['RMSE']:.4f} NLL={s['NLL']:.4f} N_eff={d['N_eff']:.1f}", flush=True)
    Man.append_table(rows, "ablation_alpha", keys=["dataset", "alpha0", "lam"])
    import pandas as pd
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "ablation_alpha.csv", index=False)
    print(f"wrote {len(rows)} alpha rows")


if __name__ == "__main__":
    main()
