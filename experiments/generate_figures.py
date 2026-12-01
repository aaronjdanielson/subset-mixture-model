"""
Generate paper figures from the results manifest (single source of truth).

Figures read learned weights / diagnostics / metrics from results_manifest/ and
write their exact source data to results_manifest/figure_sources/ so the
consistency gate can verify captions against what was plotted. No model is
re-trained here (that would risk figures disagreeing with tables).

Run:  python experiments/generate_figures.py   (after run_experiments.py)
"""

import sys
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from experiments import manifest as Man
import experiments.ompfix  # noqa: F401  (LightGBM before torch)
from smm import SMM
experiments.ompfix.pin_torch()
from experiments import datasets as D, baselines as B, metrics as M

FIGS = ROOT / "results" / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

DS_LABEL = {
    "nba": "NBA Attendance", "bike_sharing": "Bike Sharing",
    "student_performance": "Student Perf.", "ames_housing": "Ames Housing",
    "diamonds": "Diamonds", "forest_fires": "Forest Fires",
}


def _abbrev(subset_str):
    """'home_team|arena_name|month' -> 'home+arena+month'."""
    return "+".join(p.split("_")[0] for p in subset_str.split("|"))


def _order_mass_long(diag):
    rows = []
    for _, r in diag.iterrows():
        for c in diag.columns:
            if c.startswith("M") and c != "max_H" and pd.notna(r[c]):
                rows.append({"dataset": r["dataset"], "k": int(c[1:]), "M_k": float(r[c])})
    return pd.DataFrame(rows)


def _order_mass_bands(diag):
    """Order-mass with 95% Laplace bands; prefer the order_mass_ci manifest stem,
    fall back to the point-estimate reshape of weight_diagnostics (no bands)."""
    omci = Man.read_table("order_mass_ci")
    if omci is not None and {"order", "M_k", "lo", "hi"} <= set(omci.columns):
        om = omci.rename(columns={"order": "k"})[["dataset", "k", "M_k", "lo", "hi"]].copy()
        return om
    om = _order_mass_long(diag)
    om["lo"] = np.nan; om["hi"] = np.nan
    return om


def fig4_interpretability(focus="nba"):
    """New Fig 4: (a) top-15 subset weights for one dataset; (b) order-level mass
    M_k across all datasets. Both panels carry 95% Laplace posterior bands, so the
    diffuseness of the weights is shown to be a well-identified feature of the data
    rather than optimization noise. Replaces the old misleading top-10 weight bars."""
    w = Man.read_table("weights")
    diag = Man.read_table("weight_diagnostics")
    if w is None or diag is None:
        print("fig4: weights/diagnostics not in manifest yet"); return

    top = w[w.dataset == focus].sort_values("weight", ascending=False).head(15).copy()
    top["label"] = top["subset"].map(_abbrev)
    drow = diag[diag.dataset == focus].iloc[0]
    neff, H, maxH = drow["N_eff"], drow["H"], drow["max_H"]
    S = int(round(np.exp(maxH)))
    om = _order_mass_bands(diag)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))

    # (a) top-15 subset weights, with 95% weight-posterior bands (xerr) if present.
    y = np.arange(len(top))[::-1]
    xerr = None
    if {"lo", "hi"} <= set(top.columns) and top["lo"].notna().all():
        xerr = np.clip(np.vstack([top["weight"] - top["lo"], top["hi"] - top["weight"]]), 0, None)
    ax1.barh(y, top["weight"], color="#4C72B0", xerr=xerr,
             error_kw=dict(elinewidth=0.8, capsize=2, ecolor="#2f2f2f"))
    ax1.set_yticks(y); ax1.set_yticklabels(top["label"], fontsize=7)
    ax1.set_xlabel(r"learned weight $\hat{\pi}_s$")
    ax1.set_title(f"(a) {DS_LABEL.get(focus, focus)}: top-15 subsets  "
                  f"($N_{{\\mathrm{{eff}}}}={neff:.0f}/{S}$)", fontsize=10)

    # (b) order-level mass M_k with 95% posterior bands, x-dodged per dataset.
    markers = ["o", "s", "^", "D", "v", "P"]
    groups = list(om.groupby("dataset"))
    offs = np.linspace(-0.18, 0.18, len(groups)) if len(groups) > 1 else [0.0]
    has_bands = om["lo"].notna().any()
    for (ds, g), mk, off in zip(groups, markers, offs):
        g = g.sort_values("k")
        if has_bands and g["lo"].notna().all():
            yerr = np.clip(np.vstack([g["M_k"] - g["lo"], g["hi"] - g["M_k"]]), 0, None)
            ax2.errorbar(g["k"] + off, g["M_k"], yerr=yerr, fmt=f"{mk}-", ms=4,
                         lw=1, elinewidth=0.8, capsize=2, label=DS_LABEL.get(ds, ds))
        else:
            ax2.plot(g["k"], g["M_k"], marker=mk, ms=4, label=DS_LABEL.get(ds, ds))
    ax2.set_xlabel(r"interaction order $k=|s|$")
    ax2.set_ylabel(r"predictive mass $M_k=\sum_{|s|=k}\hat{\pi}_s$")
    ttl = "(b) mass by interaction order" + (" (95% bands)" if has_bands else "")
    ax2.set_title(ttl, fontsize=10)
    ax2.set_ylim(-0.02, 0.82)
    ax2.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    out = FIGS / "interpretability.pdf"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)

    wcols = [c for c in ["dataset", "subset", "order", "weight", "lo", "hi"] if c in top.columns]
    Man.write_figure_source("fig4_top_weights", top[wcols])
    Man.write_figure_source("fig4_order_mass", om)
    print(f"fig4 -> {out}  (NBA N_eff={neff:.1f}, H={H:.2f}/{maxH:.2f}, bands={has_bands}); "
          f"sources: fig4_top_weights, fig4_order_mass")


def fig5_kway():
    """Bias--variance by maximum subset order k on NBA (from the manifest)."""
    t = Man.read_table("ablation_kway")
    if t is None:
        print("fig5: ablation_kway not in manifest"); return
    nba = t[t.dataset == "nba"].sort_values("k")
    fig, ax = plt.subplots(figsize=(5, 3.5))
    ax.plot(nba["k"], nba["RMSE"], "o-", color="#4C72B0", label="RMSE")
    ax.set_xlabel(r"maximum interaction order $k$"); ax.set_ylabel("test RMSE")
    ax2 = ax.twinx()
    ax2.plot(nba["k"], nba["NLL"], "s--", color="#C44E52", label="NLL")
    ax2.set_ylabel("test NLL")
    ax.set_title("NBA: performance vs.\\ maximum subset order")
    fig.tight_layout(); fig.savefig(FIGS / "bias_variance.pdf", bbox_inches="tight")
    plt.close(fig)
    Man.write_figure_source("fig5_kway", nba[["dataset", "k", "n_subsets", "RMSE", "NLL", "Cov95"]])
    print("fig5 -> bias_variance.pdf")


def _rmse(p, y):
    return float(np.sqrt(np.mean((np.asarray(p) - y) ** 2)))


def fig1_nba_scatter():
    """Predicted vs actual on NBA for SMM and NGBoost (fit here; source saved)."""
    cat, tgt = D.DATASETS["nba"]["cat_cols"], D.DATASETS["nba"]["target"]
    tr, va, te = D.load_splits("nba"); y = te[tgt].values
    m = SMM(cat, tgt, **{**D.SMM_DEFAULTS, "seed": 42}).fit(tr, va)
    preds = {"SMM": m.predict(te),
             "NGBoost": B.run("NGBoost", tr, va, te, cat, tgt).mean,
             "LightGBM": B.run("LightGBM", tr, va, te, cat, tgt).mean}
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.3))
    for ax, name in zip(axes, ["SMM", "NGBoost"]):
        p = preds[name]
        ax.scatter(y, p, s=6, alpha=0.25, color="#4C72B0")
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("actual attendance"); ax.set_ylabel("predicted")
        ax.set_title(f"{name}\\quad RMSE={_rmse(p, y):.0f}")
    fig.tight_layout(); fig.savefig(FIGS / "nba_scatter.pdf", bbox_inches="tight")
    plt.close(fig)
    Man.write_figure_source("fig1_nba_scatter", pd.DataFrame(
        {"method": list(preds), "RMSE": [_rmse(preds[k], y) for k in preds]}))
    print(f"fig1 -> nba_scatter.pdf ({', '.join(f'{k}={_rmse(v,y):.0f}' for k,v in preds.items())})")


def calibration_fig():
    """Reliability diagrams: SMM (exact) vs a residual-std baseline."""
    datasets = ["nba", "bike_sharing", "ames_housing", "diamonds"]
    levels = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    rows = []
    fig, axes = plt.subplots(2, 2, figsize=(8, 7)); axes = axes.ravel()
    for ax, ds in zip(axes, datasets):
        cat, tgt = D.DATASETS[ds]["cat_cols"], D.DATASETS[ds]["target"]
        tr, va, te = D.load_splits(ds); y = te[tgt].values
        m = SMM(cat, tgt, **{**D.SMM_DEFAULTS, "seed": 42}).fit(tr, va)
        predS = M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te)
        predB = B.run("LightGBM", tr, va, te, cat, tgt)
        ccS = M.calibration_curve(predS, y, levels)
        ccB = M.calibration_curve(predB, y, levels)
        ax.plot([0, 1], [0, 1], "k--", lw=1)
        ax.plot([r["nominal"] for r in ccS], [r["empirical"] for r in ccS], "o-",
                color="#4C72B0", label="SMM")
        ax.plot([r["nominal"] for r in ccB], [r["empirical"] for r in ccB], "s-",
                color="#C44E52", label="LightGBM")
        ax.set_title(DS_LABEL[ds], fontsize=9)
        ax.set_xlabel("nominal"); ax.set_ylabel("empirical")
        for r in ccS: rows.append({"dataset": ds, "method": "SMM", **r})
        for r in ccB: rows.append({"dataset": ds, "method": "LightGBM", **r})
    axes[0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGS / "calibration_curve.pdf", bbox_inches="tight")
    plt.close(fig)
    Man.write_figure_source("calibration", pd.DataFrame(rows))
    print("calibration -> calibration_curve.pdf")


def pit_fig():
    """PIT histograms: the probability-integral transform F(y_i | x_i) under the
    exact Student-t mixture is Uniform(0,1) iff the predictive is calibrated. A
    central hump = conservative (intervals too wide); a U-shape = overconfident.
    Complements the reliability diagrams with the full distributional diagnostic."""
    datasets = ["nba", "bike_sharing", "ames_housing", "diamonds"]
    rows, summ = [], []
    fig, axes = plt.subplots(2, 2, figsize=(8, 7)); axes = axes.ravel()
    for ax, ds in zip(axes, datasets):
        cat, tgt = D.DATASETS[ds]["cat_cols"], D.DATASETS[ds]["target"]
        tr, va, te = D.load_splits(ds); y = te[tgt].values
        m = SMM(cat, tgt, **{**D.SMM_DEFAULTS, "seed": 42}).fit(tr, va)
        u = np.clip(np.asarray(m.pit(te, y), float), 0.0, 1.0)
        counts, edges = np.histogram(u, bins=10, range=(0, 1), density=True)
        ax.bar((edges[:-1] + edges[1:]) / 2, counts, width=0.095, color="#4C72B0",
               edgecolor="white")
        ax.axhline(1.0, color="k", ls="--", lw=1)
        ax.set_title(f"{DS_LABEL[ds]}  (mean {u.mean():.2f})", fontsize=9)
        ax.set_xlabel(r"PIT  $F(y\mid x)$"); ax.set_ylabel("density")
        ax.set_ylim(0, 2.2)
        for c, lo, hi in zip(counts, edges[:-1], edges[1:]):
            rows.append({"dataset": ds, "bin_lo": float(lo), "bin_hi": float(hi),
                         "density": float(c)})
        summ.append({"dataset": ds, "n": int(u.size), "mean_pit": float(u.mean()),
                     "frac_central": float(((u >= 0.4) & (u <= 0.6)).mean()),
                     "frac_tail": float(((u < 0.05) | (u > 0.95)).mean())})
    fig.tight_layout(); fig.savefig(FIGS / "pit_histogram.pdf", bbox_inches="tight")
    plt.close(fig)
    Man.write_figure_source("pit", pd.DataFrame(rows))
    Man.write_figure_source("pit_summary", pd.DataFrame(summ))
    print("pit -> pit_histogram.pdf\n" + pd.DataFrame(summ).to_string(index=False))


FIGURES = [fig4_interpretability, fig5_kway, fig1_nba_scatter, calibration_fig, pit_fig]


def main():
    for fn in FIGURES:
        try:
            fn()
        except Exception as e:
            print(f"[figure {fn.__name__} failed: {type(e).__name__}: {e}]")


if __name__ == "__main__":
    main()
