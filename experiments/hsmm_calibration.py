"""
Calibration of H-SMM, H-SMM-K and comparators (paper/hsmm_paper.tex, Sec. 5.7).

For every (dataset, seed) job: fit H-SMM (Student-t cells, gamma by validation log
score, as in experiments/hsmm_benchmarks.py), H-SMM-K and the categorical kernel
estimator (paired one-standard-error bandwidth rule, as in
experiments/kernel_cells_bench.py), NGBoost and CatBoost (experiments/baselines.py),
and record the randomized probability integral transform of each test response,

    PIT = F(y^-) + U (F(y^+) - F(y^-)),   U ~ Uniform(0, 1),

where (y^-, y^+] is the recorded-outcome interval of experiments/datasets.py
(Czado, Gneiting & Held 2009). For a calibrated forecast PIT is uniform on (0, 1),
also for discrete and heaped responses. The empirical coverage of the central
interval at level a is the share of PIT values in [(1 - a)/2, (1 + a)/2].
The same U is used for every method.

Usage
  python experiments/hsmm_calibration.py run [--workers 12]  -> results/tables/calibration/
  python experiments/hsmm_calibration.py merge               -> manifest stem hsmm_pit
  python experiments/hsmm_calibration.py figures             -> (from manifest stem hsmm_rows)
                                                                 results/figures/hsmm_pit.pdf,
                                                                 results/figures/hsmm_coverage.pdf,
                                                                 paper/generated/hsmm_calibration.tex
"""

import sys
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tables" / "calibration"
SEEDS = [42, 7, 13, 99, 2024]
ORDER = ["diamonds", "nba", "ames_housing", "bike_sharing", "forest_fires", "student_performance"]
NAMES = {"nba": "NBA", "bike_sharing": "Bike", "student_performance": "Student",
         "ames_housing": "Ames", "diamonds": "Diamonds", "forest_fires": "Forest"}
TITLES = {"nba": "NBA Attendance", "bike_sharing": "Bike Sharing",
          "student_performance": "Student Performance", "ames_housing": "Ames Housing",
          "diamonds": "Diamonds", "forest_fires": "Forest Fires"}
METHODS = ["H-SMM", "H-SMM-K", "Kernel", "NGBoost", "CatBoost"]
LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)


def job(name, seed):
    import experiments.ompfix  # noqa: F401
    import numpy as np
    import pandas as pd
    from scipy.stats import norm
    from experiments import datasets as D, baselines as B, kernel_baseline as KB
    from experiments.hsmm_benchmarks import fit_arm
    from smm.kernel_smm import KernelSMM

    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    lo, hi = D.recorded_interval(name, y)
    u = np.random.default_rng(10_000 + seed).uniform(size=len(y))
    t0 = time.perf_counter()
    F = {}
    m, *_ = fit_arm(cat, tgt, seed, True, True, "inverse_variance_mixture", tr, va)
    F["H-SMM"] = (m.cdf(te, lo), m.cdf(te, hi))
    k = KernelSMM(cat, tgt, hierarchical=True, seed=seed).fit(tr, va)
    F["H-SMM-K"] = (k.cdf_at(te, lo), k.cdf_at(te, hi))
    lr = KB.LiRacine(cat, tgt).fit(tr)
    F["Kernel"] = (lr.cdf_at(te, lo), lr.cdf_at(te, hi))
    for meth in ("NGBoost", "CatBoost"):
        p = B.run(meth, tr, va, te, cat, tgt)
        sd = np.maximum(np.asarray(p.std, float), 1e-12)
        F[meth] = (norm.cdf((lo - p.mean) / sd), norm.cdf((hi - p.mean) / sd))
    parts = []
    for meth, (Fl, Fh) in F.items():
        Fl, Fh = np.nan_to_num(Fl, nan=0.0), np.nan_to_num(Fh, nan=1.0)
        parts.append(pd.DataFrame({"dataset": name, "seed": seed, "method": meth,
                                   "row": np.arange(len(y)),
                                   "pit": np.clip(Fl + u * (Fh - Fl), 0.0, 1.0)}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_parquet(OUT / f"{name}_s{seed}.parquet", index=False)
    return name, seed, time.perf_counter() - t0


def run(workers):
    jobs = [(ds, s) for ds in ORDER for s in SEEDS]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for f in as_completed([ex.submit(job, ds, s) for ds, s in jobs]):
            name, seed, dt = f.result()
            print(f"{name} seed={seed} ({dt:.0f}s)", flush=True)


def merge():
    import pandas as pd
    from experiments import manifest as Man
    df = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("*_s*.parquet"))],
                   ignore_index=True)
    Man.write_table(df, "hsmm_pit")
    print(f"merged {len(df)} PIT values ({df.dataset.nunique()} datasets, "
          f"{df.seed.nunique()} seeds, {df.method.nunique()} methods)")


def coverage(pit, a):
    import numpy as np
    return float(np.mean(np.abs(np.asarray(pit) - 0.5) <= a / 2))


def figures():
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments import manifest as Man

    # PIT values are stored per row by the benchmark jobs (experiments/hsmm_benchmarks.py
    # and experiments/kernel_cells_bench.py), so the figures use the reported models.
    rename = {"H-SMM": "H-SMM", "KH-SMM": "H-SMM-K", "LiRacine": "Kernel",
              "NGBoost": "NGBoost", "CatBoost": "CatBoost"}
    df = Man.read_table("hsmm_rows")[["dataset", "seed", "method", "row", "pit"]]
    df = df[df.method.isin(rename)].dropna(subset=["pit"]).copy()
    df["method"] = df.method.map(rename)
    Man.write_table(df, "hsmm_pit")
    INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
    COL = dict(zip(METHODS, ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]))
    MARK = dict(zip(METHODS, ["o", "s", "^", "D", "v"]))
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "serif"})
    dsets = [d for d in NAMES if d in set(df.dataset)]

    # --- PIT histograms: H-SMM (top) and H-SMM-K (bottom), pooled over seeds ---- #
    fig, axes = plt.subplots(2, len(dsets), figsize=(7.0, 3.2), sharex=True, sharey=True)
    bins = np.linspace(0, 1, 11)
    ymax = 0
    for r, meth in enumerate(["H-SMM", "H-SMM-K"]):
        for c, ds in enumerate(dsets):
            ax = axes[r, c]
            p = df[(df.dataset == ds) & (df.method == meth)].pit.to_numpy()
            h, _ = np.histogram(p, bins=bins, density=True)
            ymax = max(ymax, h.max())
            ax.bar(bins[:-1], h, width=0.1, align="edge", color=COL[meth],
                   edgecolor="white", linewidth=0.8)
            ax.axhline(1.0, color=INK, lw=0.8, ls="--")
            ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", ".5", "1"])
            ax.spines[["top", "right"]].set_visible(False)
            if r == 0:
                ax.set_title(TITLES[ds], fontsize=7.5, color=INK)
            if c == 0:
                ax.set_ylabel(f"{meth}\ndensity", fontsize=7.5)
    for ax in axes.flat:
        ax.set_ylim(0, max(2.0, ymax * 1.08))
    fig.supxlabel("Randomized PIT", fontsize=8, y=0.02)
    fig.tight_layout(h_pad=0.6, w_pad=0.4)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / "figures" / f"hsmm_pit.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)

    # --- coverage error at nominal levels, one panel per dataset --------------- #
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.4), sharex=True, sharey=True)
    rows = []
    for ax, ds in zip(axes.flat, dsets):
        for meth in METHODS:
            p = df[(df.dataset == ds) & (df.method == meth)].pit.to_numpy()
            err = [100 * (coverage(p, a) - a) for a in LEVELS]
            rows += [dict(dataset=ds, method=meth, level=a, coverage=coverage(p, a))
                     for a in LEVELS]
            ax.plot(LEVELS, err, color=COL[meth], marker=MARK[meth], ms=3.6, lw=1.4,
                    label=meth, markeredgecolor="white", markeredgewidth=0.5)
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_title(TITLES[ds], fontsize=8, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_xticks([0.5, 0.7, 0.9, 0.99]); ax.set_xticklabels(["0.5", "0.7", "0.9", "0.99"])
    for ax in axes[:, 0]:
        ax.set_ylabel("Coverage $-$ nominal (points)")
    for ax in axes[1, :]:
        ax.set_xlabel("Nominal level of central interval")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(METHODS), frameon=False,
               fontsize=7.5, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / "figures" / f"hsmm_coverage.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    C = pd.DataFrame(rows)
    C.to_csv(ROOT / "results" / "tables" / "hsmm_coverage_levels.csv", index=False)

    # --- macros ------------------------------------------------------------------ #
    mac = {}
    key = {"H-SMM": "H", "H-SMM-K": "K", "Kernel": "L", "NGBoost": "N", "CatBoost": "C"}
    for ds in dsets:
        for meth in METHODS:
            p = df[(df.dataset == ds) & (df.method == meth)].pit.to_numpy()
            k = key[meth] + NAMES[ds]
            mac[f"PitMean{k}"] = f"{p.mean():.2f}"
            mac[f"PitVar{k}"] = f"{p.var():.3f}"                                  # uniform: 0.083
            mac[f"PitTail{k}"] = f"{100 * np.mean((p < 0.1) | (p > 0.9)):.0f}"   # nominal 20
            mac[f"CovFifty{k}"] = f"{coverage(p, 0.5):.2f}"
            mac[f"CovNinety{k}"] = f"{coverage(p, 0.9):.2f}"
            mac[f"CovNinetyFive{k}"] = f"{coverage(p, 0.95):.2f}"
    worst = {m: C[C.method == m].assign(e=lambda d: (d.coverage - d.level).abs()).e.max()
             for m in METHODS}
    worst_x = {m: C[(C.method == m) & (C.dataset != "forest_fires")]
               .assign(e=lambda d: (d.coverage - d.level).abs()).e.max() for m in METHODS}
    for m in METHODS:
        mac[f"CovWorst{key[m]}"] = f"{100 * worst[m]:.0f}"
        mac[f"CovWorstExF{key[m]}"] = f"{100 * worst_x[m]:.0f}"
    with open(ROOT / "paper" / "generated" / "hsmm_calibration.tex", "w") as f:
        f.write("% Generated by experiments/hsmm_calibration.py -- do not edit by hand.\n")
        for k_, v in mac.items():
            f.write(f"\\newcommand{{\\{k_}}}{{{v}}}\n")
    for k_, v in mac.items():
        print(f"  {k_} = {v}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12)
    elif cmd == "merge":
        merge()
    else:
        figures()
