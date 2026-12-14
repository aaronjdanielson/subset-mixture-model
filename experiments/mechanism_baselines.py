"""
Mechanism baselines: does SMM's learned Dirichlet-MAP weighting actually matter?

For each dataset we build the same cross-fitted NIG/Student-t components used by
SMM, then compare the full learned mixture against trivial or restricted weight
choices over the identical component dictionary:

  Uniform-mixture      pi = 1/|S|                 (no learning at all)
  Best-single-subset   one-hot on val-best subset (does aggregation beat one resolution?)
  Stacking(NNLS)       convex LS weights on OOF   (Dirichlet-MAP vs least-squares stacking)
  SMM(k=1)             singletons only            (= learned target encoding)
  SMM(k=2)             up to pairwise             (low-order interactions)

All are scored by the exact Student-t mixture, so differences isolate the weight
mechanism, not the components. Writes results_manifest/mechanism.(parquet|csv).

Run:  python experiments/mechanism_baselines.py
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
import torch
from smm import SMM, SubsetMixturePredictor, crossfit_components
from smm.cells import student_t_logpdf_np
experiments.ompfix.pin_torch()
from experiments import datasets as D, metrics as M, manifest as Man

SEED = 42


def _score_pi(full_maker, pi, te, y, label):
    pred = SubsetMixturePredictor(full_maker, torch.tensor(np.asarray(pi), dtype=torch.float32))
    p = M.Predictive(mean=pred.predict(te), kind=M.KIND_MIXTURE, smm=pred, df=te)
    return dict(method=label, **M.score(p, y))


def _best_subset_pi(full_maker, va, tgt):
    """One-hot on the subset with lowest single-component NLL on validation."""
    X = torch.tensor(va[full_maker.subset_features].to_numpy())
    c = full_maker.batch_components(X)
    yv = va[tgt].to_numpy(float)
    loc, s2, df, mask = (c[k].numpy() for k in ("loc", "scale2", "df", "mask"))
    S = loc.shape[1]
    best, best_nll = 0, np.inf
    for s in range(S):
        m = mask[:, s]
        if m.sum() < 5:
            continue
        nll = -student_t_logpdf_np(yv[m], loc[m, s], s2[m, s], df[m, s]).mean()
        if nll < best_nll:
            best_nll, best = nll, s
    pi = np.zeros(S); pi[best] = 1.0
    return pi, full_maker.subsets[best]


def _stacking_pi(cf):
    """Non-negative least-squares convex weights on out-of-fold cell means."""
    from scipy.optimize import nnls
    L = cf["loc"].numpy().astype(float)        # [n, S] OOF component means
    y = cf["y"].numpy().astype(float)
    w, _ = nnls(L, y)
    w = w if w.sum() > 0 else np.ones_like(w)
    return w / w.sum()


def run_dataset(name):
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.load_splits(name)
    y = te[tgt].values
    cf = crossfit_components(tr, cat, [tgt], K=D.SMM_DEFAULTS["K"], seed=SEED,
                             kappa0=D.SMM_DEFAULTS["kappa0"], a0=D.SMM_DEFAULTS["a0"])
    full = cf["full_maker"]
    S = full.n_subsets
    rows = []

    rows.append(_score_pi(full, np.ones(S) / S, te, y, "Uniform-mixture"))
    pi_best, best_sub = _best_subset_pi(full, va, tgt)
    r = _score_pi(full, pi_best, te, y, "Best-single-subset"); r["note"] = "|".join(best_sub)
    rows.append(r)
    rows.append(_score_pi(full, _stacking_pi(cf), te, y, "Stacking-NNLS"))

    for k in (1, 2):
        kw = {**D.SMM_DEFAULTS, "mode": "nig", "cross_fit": True, "max_order": k, "seed": SEED}
        m = SMM(cat, tgt, **kw).fit(tr, va)
        p = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
        rows.append(dict(method=f"SMM(k<={k})", **M.score(p, y)))

    for r in rows:
        r["dataset"] = name
    return rows


def main(only=None):
    all_rows = []
    for name in D.DATASETS:
        if only and name != only:
            continue
        if not D.available(name):
            continue
        print(f"=== {name} ===", flush=True)
        rows = run_dataset(name)
        for r in rows:
            print(f"  {r['method']:20s} RMSE={r['RMSE']:.4f} NLL={r['NLL']:.4f} Cov95={r['Cov95']:.3f}")
        all_rows += rows
    if all_rows:
        Man.append_table(all_rows, "mechanism", keys=["dataset", "method"])
        print(f"\nwrote {len(all_rows)} mechanism rows to {Man.MANIFEST}")


if __name__ == "__main__":
    main(only=sys.argv[1] if len(sys.argv) > 1 else None)
