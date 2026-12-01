"""
Order-restriction ablation (reviewer #5): SMM restricted to interactions of
order <= k, for k = 1..D, on every dataset. Shows whether low-order interactions
suffice or the full powerset is needed, and grounds the complexity claim
|S_k| = sum_{j<=k} C(D, j).

Writes results_manifest/ablation_kway.(parquet|csv).
"""

import sys
import pathlib
from math import comb

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man

SEED = 42


def main():
    rows = []
    for name in D.DATASETS:
        if not D.available(name):
            continue
        cat, tgt = D.DATASETS[name]["cat_cols"], D.DATASETS[name]["target"]
        tr, va, te = D.load_splits(name)
        y = te[tgt].values
        Dd = len(cat)
        for k in range(1, Dd + 1):
            kw = {**D.SMM_DEFAULTS, "mode": "nig", "cross_fit": True,
                  "max_order": k, "seed": SEED}
            m = SMM(cat, tgt, **kw).fit(tr, va)
            nS = sum(comb(Dd, j) for j in range(1, k + 1))
            p = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
            rows.append(dict(dataset=name, k=k, n_subsets=nS, full=(k == Dd),
                             **M.score(p, y)))
            print(f"{name:20s} k={k} |S_k|={nS:3d} RMSE={rows[-1]['RMSE']:.4f} "
                  f"NLL={rows[-1]['NLL']:.4f} Cov95={rows[-1]['Cov95']:.3f}", flush=True)
    Man.append_table(rows, "ablation_kway", keys=["dataset", "k"])
    import pandas as pd
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "ablation_kway.csv", index=False)
    print(f"wrote {len(rows)} k-way rows")


if __name__ == "__main__":
    main()
