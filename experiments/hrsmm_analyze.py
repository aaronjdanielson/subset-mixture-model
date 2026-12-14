"""Summarize the multi-seed HRSMM-vs-competitors study (reads the manifest)."""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from experiments import manifest as Man

pd.set_option("display.width", 200)
DATASETS = ["nba", "bike_sharing", "student_performance", "ames_housing", "diamonds", "forest_fires"]
FOCUS = ["HRSMM", "SMM", "NGBoost", "CatBoost", "LightGBM", "BayesianRidge"]


LADDER = ["smm", "hierarchy_only", "gate_only", "full", "full_gatev2"]


def analyze_ablation():
    """Decompose the HRSMM ladder: which mechanism (hierarchy / gate / gate-v2) adds value?"""
    raw = Man.read_table("hrsmm_ablation")
    if raw is None:
        return
    print("\n\n########################  HRSMM ABLATION  ########################")
    print(f"rows={len(raw)}  seeds={sorted(raw.seed.unique())}\n")
    for metric in ["NLL", "RMSE", "CRPS"]:
        piv = raw.pivot_table(index="dataset", columns="method", values=metric, aggfunc="mean")
        piv = piv.reindex(columns=[m for m in LADDER if m in piv.columns]).reindex(DATASETS)
        print(f"================ {metric} (mean; lower is better) ================")
        print(piv.round(3).to_string())
        print(f"  best variant per dataset: "
              f"{ {d: piv.loc[d].idxmin() for d in piv.index if piv.loc[d].notna().any()} }\n")

    # incremental contribution of each mechanism (per-seed paired, win over datasets)
    steps = [("hierarchy (vs SMM)", "hierarchy_only", "smm"),
             ("gate alone (vs SMM)", "gate_only", "smm"),
             ("gate given hierarchy (full vs hier-only)", "full", "hierarchy_only"),
             ("gate-v2 disagreement (full_gatev2 vs full)", "full_gatev2", "full")]
    for metric in ["NLL", "RMSE"]:
        print(f"================ incremental contribution ({metric}; helps X of 6 datasets) ============")
        for label, a, b in steps:
            wins = losses = 0; deltas = []
            for d in DATASETS:
                xa = raw[(raw.dataset == d) & (raw.method == a)].set_index("seed")[metric]
                xb = raw[(raw.dataset == d) & (raw.method == b)].set_index("seed")[metric]
                common = xa.index.intersection(xb.index)
                if not len(common):
                    continue
                dm = float((xa[common] - xb[common]).mean())
                deltas.append(dm); wins += dm < 0; losses += dm > 0
            tol = 1e-4 if metric == "NLL" else 1e-2
            sig = sum(abs(x) > tol for x in deltas)
            print(f"  {label:44s} helps {wins}/{wins+losses}  mean d={np.mean(deltas):+.4f}  (|d|>tol on {sig}/6)")

    # learned gate coefficients (mean over seeds/datasets) for full_gatev2
    import json
    coeffs = {}
    for s in raw[raw.method == "full_gatev2"]["gate_coefficients"]:
        if s:
            for k, v in json.loads(s).items():
                coeffs.setdefault(k, []).append(v)
    if coeffs:
        print("\n  full_gatev2 mean gate coefficients (sign-constrained):")
        for k, vs in coeffs.items():
            print(f"    {k:26s} {np.mean(vs):+.4f}")


def main():
    raw = Man.read_table("hrsmm_multiseed")
    if raw is None:
        print("hrsmm_multiseed not in manifest yet")
        analyze_ablation(); return
    seeds = sorted(raw.seed.unique())
    print(f"rows={len(raw)}  methods={raw.method.nunique()}  seeds={seeds}\n")

    # mean +/- std per dataset x method
    g = raw.groupby(["dataset", "method"])
    mean = g[["RMSE", "NLL", "CRPS", "Cov95"]].mean()
    std = g[["NLL", "RMSE"]].std()

    for metric in ["NLL", "RMSE", "CRPS"]:
        print(f"\n================ {metric} (mean; lower is better) ================")
        piv = raw.pivot_table(index="method", columns="dataset", values=metric, aggfunc="mean")
        piv = piv.reindex([m for m in FOCUS if m in piv.index])[DATASETS]
        print(piv.round(3).to_string())
        # HRSMM rank per dataset among ALL methods
        full = raw.pivot_table(index="method", columns="dataset", values=metric, aggfunc="mean")
        ranks = {d: int((full[d] < full.loc["HRSMM", d]).sum()) + 1 for d in DATASETS}
        print("  HRSMM rank (of %d):" % full.shape[0], {d: ranks[d] for d in DATASETS})

    # head-to-head: HRSMM vs each competitor across datasets (per-seed paired)
    print("\n================ HEAD-TO-HEAD: HRSMM vs competitor (per-seed paired mean delta) ============")
    print("(negative delta = HRSMM better; win/loss counts over 6 datasets)")
    for metric in ["NLL", "RMSE", "CRPS"]:
        print(f"\n  -- {metric} --")
        for comp in ["NGBoost", "CatBoost", "LightGBM", "BayesianRidge", "SMM"]:
            wins = losses = 0
            deltas = []
            for d in DATASETS:
                hr = raw[(raw.dataset == d) & (raw.method == "HRSMM")].set_index("seed")[metric]
                co = raw[(raw.dataset == d) & (raw.method == comp)].set_index("seed")[metric]
                common = hr.index.intersection(co.index)
                if not len(common):
                    continue
                dmean = float((hr[common] - co[common]).mean())
                deltas.append(dmean)
                wins += dmean < 0; losses += dmean > 0
            print(f"    vs {comp:14s} win {wins}/{wins+losses}  mean delta over datasets={np.mean(deltas):+.4f}")

    analyze_ablation()


if __name__ == "__main__":
    main()
