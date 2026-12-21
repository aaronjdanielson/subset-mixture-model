"""
Synthetic recovery: does SMM place predictive mass on the true interaction
structure, and is it robust to irrelevant (noise) features?

DGP over categorical features x1..xD:
    y = 4*[x1 == 0] + 3*[(x2 == 1) & (x3 == 2)] + noise
so the true signal is a 1-way effect (x1) and a 2-way interaction (x2, x3);
x4.. are irrelevant. We fit SMM and check that (i) order mass concentrates on
k in {1, 2}, (ii) the true subsets {x1} and {x2,x3} rank highly, and (iii)
weight on subsets involving only noise features stays small. We also sweep the
number of extra noise features (noise-robustness).

Writes results_manifest/synthetic_recovery.(parquet|csv) and noise_robustness.
"""

import sys
import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401
from smm import SMM, weight_diagnostics
experiments.ompfix.pin_torch()
from experiments import metrics as M, manifest as Man

SEED = 42


def make_data(n, D, seed):
    rng = np.random.default_rng(seed)
    cols = {f"x{i+1}": rng.integers(0, [4, 3, 4] [i] if i < 3 else 4, n) for i in range(D)}
    df = pd.DataFrame(cols)
    y = 4.0 * (df["x1"] == 0) + 3.0 * ((df["x2"] == 1) & (df["x3"] == 2)) \
        + rng.normal(0, 1.0, n)
    df["y"] = y
    return df


def _rank_of(subsets, weights, target_subset):
    order = np.argsort(weights)[::-1]
    names = [subsets[i] for i in order]
    tset = tuple(sorted(target_subset))
    for r, s in enumerate(names):
        if tuple(sorted(s)) == tset:
            return r + 1, float(weights[subsets.index(s)])
    return None, 0.0


def run_one(D, n=3000, seed=SEED):
    df = make_data(n, D, seed)
    feats = [f"x{i+1}" for i in range(D)]
    tr, va, te = df[:int(.7*n)], df[int(.7*n):int(.85*n)], df[int(.85*n):]
    m = SMM(feats, "y", mode="nig", cross_fit=True, kappa0=1.0, epochs=300, seed=seed).fit(tr, va)
    subs = [tuple(s) for s in m.subsets_]
    w = m.weight_vector_.numpy()
    diag = weight_diagnostics(m.subsets_, m.weight_vector_)
    rank1, w1 = _rank_of(subs, w, ("x1",))
    rank23, w23 = _rank_of(subs, w, ("x2", "x3"))
    _, w123 = _rank_of(subs, w, ("x1", "x2", "x3"))
    noise_mass = float(sum(wi for s, wi in zip(subs, w)
                           if all(f in {f"x{j}" for j in range(4, D + 1)} for f in s)))
    p = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
    return dict(D=D, n=n, rank_x1=rank1, weight_x1=w1,
                rank_x2x3=rank23, weight_x2x3=w23, weight_x1x2x3=w123, noise_mass=noise_mass,
                H=diag["H"], N_eff=diag["N_eff"],
                **{f"M{k}": v for k, v in diag["order_mass"].items()},
                RMSE=M.score(p, te["y"].values)["RMSE"])


def main():
    rec = run_one(D=4)
    Man.append_table([rec], "synthetic_recovery", keys=["D", "n"])
    print("recovery (D=4):", {k: (round(v, 3) if isinstance(v, float) else v)
                              for k, v in rec.items()})

    noise = [run_one(D=Dn) for Dn in (4, 5, 6)]
    Man.append_table(noise, "noise_robustness", keys=["D", "n"])
    for r in noise:
        print(f"  D={r['D']} noise_mass={r['noise_mass']:.3f} "
              f"rank(x1)={r['rank_x1']} rank(x2,x3)={r['rank_x2x3']}")
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    pd.DataFrame([rec]).to_csv(ROOT / "results" / "tables" / "synthetic_recovery.csv", index=False)
    pd.DataFrame(noise).to_csv(ROOT / "results" / "tables" / "noise_robustness.csv", index=False)


if __name__ == "__main__":
    main()
