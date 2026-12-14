"""
Cell-model ablation (reviewer #4): Gaussian plug-in vs conjugate NIG/Student-t
cells at varying shrinkage strength kappa0. Demonstrates that the plug-in
overconfidence (catastrophic NLL) is fixed by the conjugate cell model, and how
kappa0 trades point accuracy for calibration.

Labels follow the clean naming (no "kappa0=0 == plug-in" claim): the plug-in is
its own row; the NIG rows sweep kappa0.

Writes results_manifest/ablation_shrinkage.(parquet|csv).
"""

import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man

SEED = 42

VARIANTS = [
    ("SMM-Gaussian-plugin", dict(mode="plugin", cross_fit=False)),
    ("SMM-NIG(kappa0=0.5)", dict(mode="nig", cross_fit=True, kappa0=0.5)),
    ("SMM-NIG(kappa0=1)",   dict(mode="nig", cross_fit=True, kappa0=1.0)),
    ("SMM-NIG(kappa0=5)",   dict(mode="nig", cross_fit=True, kappa0=5.0)),
    ("SMM-NIG(kappa0=20)",  dict(mode="nig", cross_fit=True, kappa0=20.0)),
]


def main():
    rows = []
    for name in D.DATASETS:
        if not D.available(name):
            continue
        cat, tgt = D.DATASETS[name]["cat_cols"], D.DATASETS[name]["target"]
        tr, va, te = D.load_splits(name)
        y = te[tgt].values
        for label, kw in VARIANTS:
            m = SMM(cat, tgt, **{**D.SMM_DEFAULTS, **kw, "seed": SEED}).fit(tr, va)
            p = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
            rows.append(dict(dataset=name, variant=label, **M.score(p, y)))
            print(f"{name:20s} {label:22s} RMSE={rows[-1]['RMSE']:.4f} "
                  f"NLL={rows[-1]['NLL']:.4f} Cov95={rows[-1]['Cov95']:.3f}", flush=True)
    Man.append_table(rows, "ablation_shrinkage", keys=["dataset", "variant"])
    import pandas as pd
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "shrinkage_ablation.csv", index=False)
    print(f"wrote {len(rows)} shrinkage rows")


if __name__ == "__main__":
    main()
