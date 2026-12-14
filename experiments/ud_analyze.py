"""Summarize the Tier-1 UD synthetic results into the four scientific questions.

Reads manifest stems ``ud_synth_rare`` and ``ud_synth_negative`` and prints:
  Q1 DISCOVERY      -- recovery rate / rank of the true exception; false exceptions
  Q2 COMPRESSION    -- component counts across pruning modes at equal performance
  Q3 COMPETITIVENESS-- aggregate + in-cell leaderboard vs fixed-k SMM and trees
  Q4 NEGATIVE CTRL  -- does UD collapse / avoid hallucinating on no-high-order-signal
Run:  python experiments/ud_analyze.py
"""
import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd
from experiments import manifest as Man

pd.set_option("display.width", 160)
UD = ["UD-noprune", "UD-unused", "UD-backward"]
ORDER = ["SMM-k1", "SMM-k2", "SMM-k3", *UD, "CatBoost", "LightGBM", "NGBoost"]


def _reindex(df, idx):
    return df.reindex([m for m in idx if m in df.index])


def main():
    rare = Man.read_table("ud_synth_rare")
    neg = Man.read_table("ud_synth_negative")
    if rare is None:
        print("no ud_synth_rare in manifest yet"); return

    print(f"rare rows={len(rare)}  configs={rare[['sweep','level']].drop_duplicates().shape[0]}  "
          f"seeds={sorted(rare.seed.unique())}\n")

    # Q3 (aggregate + in-cell) at the base config -------------------------------
    base = rare[rare.sweep == "base"]
    cols = dict(RMSE=("RMSE", "mean"), NLL=("NLL", "mean"), CRPS=("CRPS", "mean"),
                Cov95=("Cov95", "mean"), n_comp=("n_components", "mean"))
    if "in_cell_rmse" in base:
        cols["in_cell_RMSE"] = ("in_cell_rmse", "mean")
    lead = _reindex(base.groupby("method").agg(**cols), ORDER)
    print("=== Q3 BASE leaderboard (mean over seeds; in_cell = RMSE on exception rows) ===")
    print(lead.round(3).to_string(), "\n")

    # Q1 discovery over all rare configs ---------------------------------------
    ud = rare[rare.method.isin(UD)]
    rec = _reindex(ud.groupby("method").agg(
        recovery=("recovered", "mean"), median_rank=("true_rank", "median"),
        mean_false_exc=("n_false_exceptions", "mean"), mean_ncomp=("n_components", "mean"),
        mean_exc=("n_exceptions", "mean")), UD)
    print("=== Q1 DISCOVERY (all rare configs) ===")
    print(rec.round(2).to_string(), "\n")

    # Q1 recovery vs each swept factor (UD-unused) ------------------------------
    for f in ["dsig", "prob", "n", "order", "D"]:
        sub = rare[(rare.sweep.isin([f, "base"])) & (rare.method == "UD-unused")]
        if len(sub):
            r = sub.groupby(f)["recovered"].mean()
            print(f"  UD-unused recovery vs {f:5s}: " + "  ".join(f"{k}={v:.2f}" for k, v in r.items()))
    print()

    # Q3 in-cell RMSE vs signal strength ---------------------------------------
    if "in_cell_rmse" in rare:
        dd = rare[rare.sweep.isin(["dsig", "base"])]
        piv = dd.pivot_table(index="dsig", columns="method", values="in_cell_rmse", aggfunc="mean")
        keep = [m for m in ["SMM-k2", "SMM-k3", "UD-unused", "UD-backward", "CatBoost"] if m in piv.columns]
        print("=== Q3 in-cell RMSE (exception rows) vs signal strength dsig ===")
        print(piv[keep].round(2).to_string(), "\n")

    # Q2 compression: components vs performance across pruning modes ------------
    comp = _reindex(ud.groupby("method").agg(
        n_comp=("n_components", "mean"), n_pruned=("n_pruned", "mean"),
        NLL=("NLL", "mean"), in_cell=("in_cell_rmse", "mean") if "in_cell_rmse" in ud else ("RMSE", "mean")),
        UD)
    print("=== Q2 COMPRESSION (pruning mode: components vs quality, all rare configs) ===")
    print(comp.round(3).to_string(), "\n")

    # Q4 negative controls -----------------------------------------------------
    if neg is not None:
        print("=== Q4 NEGATIVE CONTROLS (mean over seeds) ===")
        for ctrl in ["low_order", "xor", "noise"]:
            c = neg[neg.control == ctrl]
            if not len(c):
                continue
            t = _reindex(c.groupby("method").agg(
                NLL=("NLL", "mean"), RMSE=("RMSE", "mean"),
                n_exc=("n_exceptions", "mean"), n_comp=("n_components", "mean")),
                ["SMM-k1", "SMM-k2", *UD, "CatBoost"])
            print(f"\n-- control = {ctrl} --")
            print(t.round(3).to_string())


if __name__ == "__main__":
    main()
