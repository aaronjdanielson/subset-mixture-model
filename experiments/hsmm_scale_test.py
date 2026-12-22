"""H-SMM and H-SMM-K on two large all-categorical datasets (smm/scalable.py),
on the split of experiments/smmboost_scale_test.py (one random 70/15/15 split, seed 42),
so the SMMBoost and default LightGBM / CatBoost results printed by that script apply.

  sgemm         SGEMM GPU kernel performance (OpenML 44961), D = 14; response log(Run1),
                Run1 recorded to 0.01 ms.
  black_friday  Black Friday (OpenML 41540), D = 9; response Purchase, whole numbers (currency not stated).

The weights (and, for kernel cells, the bandwidth and gamma) are fitted on `--rows`
training rows and `--rows` validation rows; cell statistics and predictions use every
training row. LS is the log score of the recorded outcome.

This script does not import LightGBM, so torch can use several threads (`--threads`).

Usage: python -I experiments/hsmm_scale_test.py <dataset> <path to OpenML parquet>
       [--method student|kernel|both] [--rows R] [--threads T]
"""
import sys
import json
import time
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from experiments import datasets as D  # noqa: E402
from smm import scalable as SH  # noqa: E402

OUT = ROOT / "results" / "tables" / "hsmm_scale"


def load(name, path):
    """As experiments/smmboost_scale_test.load."""
    df = pd.read_parquet(path)
    if name == "sgemm":
        cats = [c for c in df.columns if c not in ("Run1", "Run2", "Run3", "Run4")]
        df = df[cats].assign(y=np.log(df["Run1"].astype(float)))
    elif name == "black_friday":
        cats = [c for c in df.columns if c != "Purchase"]
        df = df[cats].assign(y=df["Purchase"].astype(float))
    else:
        raise KeyError(name)
    for c in cats:
        df[c] = df[c].astype(str)
    return df.dropna().reset_index(drop=True), cats


def recorded(name, y):
    if name == "sgemm":
        r = np.round(np.exp(y), 2)
        return np.log(r - 0.005), np.log(r + 0.005)
    p = np.round(y)
    return p - 0.5, p + 0.5


def arg(flag, default, cast=int):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def main():
    name, path = sys.argv[1], sys.argv[2]
    method = arg("--method", "both", str)
    rows, threads, seed = arg("--rows", 4000), arg("--threads", 8), 42
    torch.set_num_threads(threads)
    full, cats = load(name, path)
    tr, va, te = D.resplit(full, cats, "y", seed)
    y = te["y"].to_numpy(float)
    bins = recorded(name, y)
    print(f"{name}: train/val/test {len(tr)}/{len(va)}/{len(te)}, D={len(cats)}, "
          f"|S|={2 ** len(cats) - 1}, weight rows {rows}, threads {threads}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    todo = ["student", "kernel"] if method == "both" else [method]
    for meth in todo:
        t0 = time.perf_counter()
        if meth == "student":
            m = SH.StudentHSMM(cats, "y", seed=seed, fit_rows=rows, val_rows=rows,
                               prune_eps=1e-3, prune_max=1024, gauss_df=1000,
                               verbose=True).fit(tr, va)
            label, extra = "H-SMM", dict(gamma=m.gamma_)
        else:
            m = SH.KernelHSMM(cats, "y", seed=seed, fit_rows=rows, val_rows=rows, exact=False,
                              G=4096, weight_dtype=torch.float32, h_dtype=np.float32,
                              verbose=True).fit(tr, va)
            label, extra = "H-SMM-K", dict(gamma=m.gamma_, h_mult=m.h_mult_)
        t_fit = time.perf_counter() - t0
        res, _ = m.score(te, bins=bins)
        res.update(extra, fit_seconds=t_fit, score_seconds=m.score_seconds_)
        if meth == "student":
            res.update(max_components_kept=int(getattr(m, "max_kept_", -1)),
                       dropped_weight_max=getattr(m, "dropped_max_", np.nan),
                       dropped_weight_mean=getattr(m, "dropped_mean_", np.nan))
            print(f"  CDF scores on at most {res['max_components_kept']} components per row; "
                  f"weight dropped: max {res['dropped_weight_max']:.2e}, "
                  f"mean {res['dropped_weight_mean']:.2e}", flush=True)
        results[label] = res
        print(f"{label}: RMSE {res['RMSE']:.4f}  CRPS {res['CRPS']:.4f}  LS {res['LS']:.4f}  "
              f"Cov95 {res['Cov95']:.3f}  ({', '.join(f'{k} {v}' for k, v in extra.items())}; "
              f"fit {t_fit:.0f}s, scoring {m.score_seconds_:.0f}s)", flush=True)
        with open(OUT / f"{name}.json", "w") as fh:
            json.dump(results, fh, indent=1, default=float)


if __name__ == "__main__":
    main()
