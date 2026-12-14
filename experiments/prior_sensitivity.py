"""
Prior-sensitivity ablation (NBA): is the diffuse-weights interpretation an
artifact of the prior, or a feature of the data?

We refit SMM on NBA under structurally different `SubsetPrior`s and report both
predictive accuracy and the interpretability headline (effective number of
subsets N_eff and intermediate-order mass M2+M3). Two questions the reviewer
raised are answered directly:

  * Soft structural priors (strong low-order tilt, high-order penalty, a domain
    boost on arena) leave the fit and the diffuse profile essentially unchanged
    -> the interpretation is data-driven, not a prior artifact.
  * Hard structural restrictions (SubsetPrior.exclude_order_ge) shrink the
    dictionary and let us price the excluded resolutions in NLL -> the
    intermediate orders carry signal; the model is not merely riding a prior.

This exercises the SubsetPrior API end-to-end and is distinct from the (alpha0,
lambda) Dirichlet sweep in ablation_alpha.py (which reweights smoothly but never
changes the subset class or encodes a named domain belief).

Writes results_manifest/prior_sensitivity.(parquet|csv).
"""

import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM, SubsetPrior, weight_diagnostics
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man

SEED = 42
DATASET = "nba"

# (label, subset_prior). None = the paper default (symmetric Dirichlet, alpha0=0.1).
# arena_name is the venue feature; boosting it encodes a plausible domain belief.
VARIANTS = [
    ("default",            None),
    ("low-order tilt",     SubsetPrior.order_decay(lam=1.0, strength=1.0)),
    ("high-order penalty", SubsetPrior.uniform(0.1).penalize_order_ge(4, 0.1)),
    ("boost arena",        SubsetPrior.uniform(0.1).boost_features("arena_name", 5.0)),
    ("exclude order 4+",   SubsetPrior.uniform(0.1).exclude_order_ge(4)),
    ("orders 1 to 2 only", SubsetPrior.uniform(0.1).exclude_order_ge(3)),
]


def main():
    cat, tgt = D.DATASETS[DATASET]["cat_cols"], D.DATASETS[DATASET]["target"]
    tr, va, te = D.load_splits(DATASET)
    y = te[tgt].values
    base = {k: v for k, v in D.SMM_DEFAULTS.items()}
    base.update(mode="nig", seed=SEED)

    rows = []
    for label, prior in VARIANTS:
        m = SMM(cat, tgt, subset_prior=prior, **base).fit(tr, va)
        d = weight_diagnostics(m.subsets_, m.weight_vector_)
        om = d["order_mass"]
        p = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
        s = M.score(p, y)
        m23 = float(om.get(2, 0.0) + om.get(3, 0.0))
        rows.append(dict(dataset=DATASET, setting=label, n_subsets=len(m.subsets_),
                         RMSE=s["RMSE"], NLL=s["NLL"], CRPS=s["CRPS"], Cov95=s["Cov95"],
                         N_eff=d["N_eff"], M23=m23))
        print(f"{label:24s} |S|={len(m.subsets_):3d} RMSE={s['RMSE']:.0f} "
              f"NLL={s['NLL']:.3f} N_eff={d['N_eff']:.1f} M2+M3={m23:.2f}", flush=True)

    Man.append_table(rows, "prior_sensitivity", keys=["dataset", "setting"])
    import pandas as pd
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(ROOT / "results" / "tables" / "prior_sensitivity.csv", index=False)
    print(f"wrote {len(rows)} prior-sensitivity rows")


if __name__ == "__main__":
    main()
