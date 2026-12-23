"""When does borrowing from partial matches pay? Replicated simulation for the risk
benchmark of paper/hsmm_paper.tex, Appendix app:risk.

Three categorical features with eight levels each (512 full combinations, 64 cells per
pair of features). Response y = mu(x) + 0.5 e, e standard normal, with mu of unit
variance under one of four structures:

  pairwise    mu = sum of three random two-feature tables: the parents of a full cell
              (its two-feature cells) carry information about it.
  three-way   mu is a random three-feature table with all two-feature projections removed:
              the parents are no more informative than the root.
  misleading  mu as in "pairwise" except on a random 15% of the full combinations, where
              mu = -2 x (pairwise value): there the closest partial matches point the wrong
              way.
  duplicate   x3 is a copy of x1 and mu a random table of (x1, x2): every three-feature cell
              equals a two-feature cell, so the extra feature adds overlap but no information.

Training sizes n in {500, 2000, 8000} (about 1, 4, and 16 training observations per full
combination, and 8, 31, and 125 per two-feature cell), 500 validation and 4,000 test
inputs, 15 replications per setting, each with new tables and data. Methods: H-SMM and
SMM (global) with Student-t cells, H-SMM-K and SMM-K with kernel cells, all at the
settings of the benchmarks (smm/scalable.py, exact). Test inputs are
stratified by the training count of their full combination (0, 1-2, 3-9, 10+) and, for
"misleading", by whether the combination is an exception.

Usage
  python experiments/hsmm_risk_sim.py run [--workers 4]   -> results/tables/risk_sim/
  python experiments/hsmm_risk_sim.py merge                -> manifest stem risk_sim
"""
import sys
import json
import time
import pathlib
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = ROOT / "results" / "tables" / "risk_sim"
STRUCTURES = ("pairwise", "three-way", "misleading", "duplicate")
NS = (500, 2000, 8000)
REPS = range(15)
L = 8
SIGMA = 0.5
STRATA = [("0", 0, 0), ("1-2", 1, 2), ("3-9", 3, 9), ("10+", 10, 10 ** 9)]


def _std(a):
    return (a - a.mean()) / a.std()


def make_data(structure, n, rep, n_val=500, n_test=4000, return_table=False):
    """Train, validation and test frames; with return_table=True, also the table of
    mu over all L^3 full combinations (on the scale of the rows) and the exception mask
    (structures "pairwise" and "misleading" only). The draws do not depend on it."""
    rng = np.random.default_rng([rep, n, STRUCTURES.index(structure), 77])
    N = n + n_val + n_test
    X = rng.integers(0, L, size=(N, 3))
    exc_cells = np.zeros((L, L, L), bool)
    if structure == "duplicate":
        X[:, 2] = X[:, 0]
        mu = rng.normal(size=(L, L))[X[:, 0], X[:, 1]]
    elif structure == "three-way":
        T = rng.normal(size=(L, L, L))
        for ax in range(3):                       # remove every one- and two-way projection
            T = T - T.mean(axis=ax, keepdims=True)
        mu = T[X[:, 0], X[:, 1], X[:, 2]]
    else:
        A, B, C = (rng.normal(size=(L, L)) for _ in range(3))
        P = A[X[:, 0], X[:, 1]] + B[X[:, 0], X[:, 2]] + C[X[:, 1], X[:, 2]]
        mu = P.copy()
        if structure == "misleading":
            exc_cells = rng.uniform(size=(L, L, L)) < 0.15
            exc = exc_cells[X[:, 0], X[:, 1], X[:, 2]]
            mu = np.where(exc, -2.0 * P, P)
    table = None
    if return_table and structure in ("pairwise", "misleading"):
        Pt = A[:, :, None] + B[:, None, :] + C[None, :, :]
        table = (np.where(exc_cells, -2.0 * Pt, Pt) - mu.mean()) / mu.std()
    mu = _std(mu)
    y = mu + SIGMA * rng.normal(size=N)
    df = pd.DataFrame(X, columns=["x1", "x2", "x3"]).assign(y=y)
    df["exception"] = exc_cells[X[:, 0], X[:, 1], X[:, 2]]
    tr, va, te = df.iloc[:n], df.iloc[n:n + n_val], df.iloc[n + n_val:]
    out = [d.reset_index(drop=True) for d in (tr, va, te)]
    if return_table:
        assert table is None or np.allclose(table[X[:, 0], X[:, 1], X[:, 2]], mu)
        return out, table, exc_cells
    return out


def _abs_normal(a, v):
    """E|Z| for Z ~ N(a, v), elementwise."""
    from scipy.stats import norm
    sd = np.sqrt(v)
    return sd * np.sqrt(2 / np.pi) * np.exp(-a * a / (2 * v)) + a * (1 - 2 * norm.cdf(-a / sd))


def _expected_crps(means, mu):
    """Expected CRPS of the equal-weight mixture of N(m_j, SIGMA^2) when Y ~ N(mu, SIGMA^2)."""
    m = np.asarray(means, float)
    v = SIGMA ** 2
    return (_abs_normal(m - mu, 2 * v).mean()
            - 0.5 * _abs_normal(m[:, None] - m[None, :], 2 * v).mean())


def exception_population():
    """For every exception of the "misleading" structure (all n and replications), the
    expected CRPS, in the population, of three forecasts of its outcome distribution
    N(mu_c, SIGMA^2): the root (all L^3 combinations), the equal-weight mixture of its
    three two-feature parents (each the L combinations that share two of its values), and
    the same two forecasts without the exception's own combination, the situation of an
    exception absent from training. Uniform inputs, as in make_data."""
    rows = []
    for n in NS:
        for rep in REPS:
            _, T, E = make_data("misleading", n, rep, return_table=True)
            root = T.ravel()
            for a, b, c in zip(*np.nonzero(E)):
                par = [T[a, b, :], T[a, :, c], T[:, b, c]]
                own = [c, b, a]                          # position of the exception in each
                inc = np.concatenate(par)
                exc = np.concatenate([np.delete(p, i) for p, i in zip(par, own)])
                mu = T[a, b, c]
                root_out = np.delete(root, np.ravel_multi_index((a, b, c), T.shape))
                rows.append(dict(n=n, rep=rep, crps_root=_expected_crps(root, mu),
                                 crps_par=_expected_crps(inc, mu),
                                 crps_root_out=_expected_crps(root_out, mu),
                                 crps_par_out=_expected_crps(exc, mu),
                                 dist_root=abs(root.mean() - mu), dist_par=abs(inc.mean() - mu),
                                 dist_root_out=abs(root_out.mean() - mu),
                                 dist_par_out=abs(exc.mean() - mu)))
    return pd.DataFrame(rows)


def job(structure, n, rep):
    import torch
    torch.set_num_threads(1)
    from smm import scalable as SH
    t0 = time.perf_counter()
    tr, va, te = make_data(structure, n, rep)
    feats = ["x1", "x2", "x3"]
    cnt = tr.groupby(feats).size().rename("n_full").reset_index()
    nf = te[feats].merge(cnt, on=feats, how="left")["n_full"].fillna(0).to_numpy(int)
    rows = pd.DataFrame({"n_full": nf, "exception": te["exception"].to_numpy()})
    for label, mk in (("H", lambda: SH.StudentHSMM(feats, "y", seed=rep)),
                      ("G", lambda: SH.StudentHSMM(feats, "y", seed=rep, pool_location=False,
                                                   pool_scale=False)),
                      ("HK", lambda: SH.KernelHSMM(feats, "y", seed=rep)),
                      ("K", lambda: SH.KernelHSMM(feats, "y", seed=rep, hierarchical=False))):
        m = mk().fit(tr, va)
        _, r = m.score(te)
        rows[f"crps_{label}"] = r["crps"]
    out = []
    groups = [("all", np.ones(len(rows), bool))]
    groups += [(f"n_full {lab}", (rows.n_full >= lo) & (rows.n_full <= hi)) for lab, lo, hi in STRATA]
    if structure == "misleading":
        groups += [("exception", rows.exception.to_numpy()), ("regular", ~rows.exception.to_numpy())]
    for g, mask in groups:
        mask = np.asarray(mask)
        if mask.sum() == 0:
            continue
        b = rows[mask]
        out.append(dict(structure=structure, n=n, rep=rep, group=g, n_rows=int(mask.sum()),
                        **{f"crps_{k}": float(b[f"crps_{k}"].mean()) for k in ("H", "G", "HK", "K")}))
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(out).to_csv(OUT / f"{structure}_n{n}_r{rep}.csv", index=False)
    return structure, n, rep, time.perf_counter() - t0


def run(workers):
    jobs = [(s, n, r) for s in STRUCTURES for n in NS for r in REPS
            if not (OUT / f"{s}_n{n}_r{r}.csv").exists()]
    print(f"{len(jobs)} jobs", flush=True)
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(workers, mp_context=ctx, max_tasks_per_child=1) as ex:
        futs = {ex.submit(job, *j): j for j in jobs}
        for i, f in enumerate(as_completed(futs)):
            try:
                s, n, r, dt = f.result()
                if i % 20 == 0:
                    print(f"{i + 1}/{len(jobs)} {s} n={n} rep={r} ({dt:.0f}s)", flush=True)
            except Exception as e:
                print(f"job {futs[f]} failed: {e!r}", flush=True)


def merge():
    from experiments import manifest as Man
    df = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*.csv"))], ignore_index=True)
    df["gain_t"] = 100 * (df.crps_H / df.crps_G - 1)        # parent vs root pooling, %
    df["gain_k"] = 100 * (df.crps_HK / df.crps_K - 1)
    Man.write_table(df, "risk_sim")
    s = df.groupby(["structure", "n", "group"]).agg(
        rows=("n_rows", "mean"), gain_t=("gain_t", "mean"), se_t=("gain_t", "sem"),
        gain_k=("gain_k", "mean"), se_k=("gain_k", "sem"), reps=("rep", "count"))
    pd.set_option("display.width", 200)
    print(s.round(2).to_string())


LABELS = {"pairwise": "Pairwise structure", "three-way": "Pure three-way structure",
          "misleading": "Misleading partial matches", "duplicate": "Duplicated feature"}
BLUES = {500: "#84b9f3", 2000: "#257de0", 8000: "#0f4a96"}       # ordinal ramp (validated)
HEAD = "% auto-generated by experiments/hsmm_risk_sim.py -- do not edit\n"


def tables():
    """Figure (paired CRPS change by support stratum), table and macros."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments import manifest as Man
    df = Man.read_table("risk_sim")
    g = df.groupby(["structure", "n", "group"]).agg(
        gain_t=("gain_t", "mean"), se_t=("gain_t", "sem"), gain_k=("gain_k", "mean"),
        se_k=("gain_k", "sem"), rows=("n_rows", "mean"), reps=("rep", "count")).reset_index()
    strata = [f"n_full {lab}" for lab, _, _ in STRATA]
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.9), sharex=True, sharey="row")
    for i, (col, se, fam) in enumerate((("gain_t", "se_t", "Student-$t$ cells"),
                                        ("gain_k", "se_k", "Kernel cells"))):
        for j, st in enumerate(STRUCTURES):
            ax = axes[i, j]
            ax.axhline(0, color="#9a9a9a", lw=0.8, zorder=1)
            for k, n in enumerate(NS):
                d = g[(g.structure == st) & (g.n == n) & g.group.isin(strata)].copy()
                d = d[d.rows >= 20]
                d = d.assign(pos=[strata.index(v) for v in d.group]).sort_values("pos")
                xs = d.pos + (k - 1) * 0.18
                ax.errorbar(xs, d[col], yerr=2 * d[se].fillna(0), fmt="o-", ms=3.6, lw=1.2,
                            elinewidth=0.9, capsize=0, color=BLUES[n], zorder=3,
                            label=f"$n={n:,}$".replace(",", "{,}"))
            ax.set_xticks(range(len(strata)))
            ax.set_xticklabels([v.split()[-1].replace("-", "\u2013") for v in strata], fontsize=7)
            ax.tick_params(axis="y", labelsize=7, length=2)
            ax.tick_params(axis="x", length=2)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0:
                ax.set_title(LABELS[st], fontsize=7.5)
            if j == 0:
                ax.set_ylabel(f"{fam}\nCRPS change (%)", fontsize=7.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, frameon=False,
               handlelength=1.4, bbox_to_anchor=(0.5, 1.0))
    fig.supxlabel("Training count of the full combination of a test input", fontsize=7.5)
    fig.tight_layout(pad=0.4, w_pad=0.6, h_pad=0.6, rect=(0, 0, 1, 0.94))
    figdir = ROOT / "results" / "figures"
    fig.savefig(figdir / "hsmm_risk_sim.pdf")
    fig.savefig(figdir / "hsmm_risk_sim.png", dpi=150)
    # table: all test inputs and, for "misleading", the exceptions
    lines, mac = [], {}
    key = {"pairwise": "Pw", "three-way": "Tw", "misleading": "Ms", "duplicate": "Dp"}
    nn = {500: "Sm", 2000: "Md", 8000: "Lg"}           # macro names cannot contain digits
    def cell(v, e):
        return ("$-$" if v < 0 else "$+$") + f"{abs(v):.1f} ({e:.1f})"
    for st in STRUCTURES:
        for n in NS:
            r = g[(g.structure == st) & (g.n == n) & (g.group == "all")].iloc[0]
            extra = ""
            if st == "misleading":
                e = g[(g.structure == st) & (g.n == n) & (g.group == "exception")].iloc[0]
                extra = f" & {cell(e.gain_t, e.se_t)} & {cell(e.gain_k, e.se_k)}"
                mac[f"RsMsExcT{nn[n]}"] = f"{e.gain_t:+.1f}".replace("+", "$+$").replace("-", "$-$")
                mac[f"RsMsExcK{nn[n]}"] = f"{e.gain_k:+.1f}".replace("+", "$+$").replace("-", "$-$")
            else:
                extra = " & -- & --"
            lines.append(f"{LABELS[st] if n == NS[0] else ''} & {n:,} & ".replace(",", "{,}")
                         + f"{cell(r.gain_t, r.se_t)} & {cell(r.gain_k, r.se_k)}{extra} \\\\")
            for col, fam in (("gain_t", "T"), ("gain_k", "K")):
                mac[f"Rs{key[st]}{fam}{nn[n]}"] = (f"{r[col]:+.1f}".replace("+", "$+$")
                                               .replace("-", "$-$"))
            for lab, _, _ in STRATA:
                rr = g[(g.structure == st) & (g.n == n) & (g.group == f"n_full {lab}")]
                if len(rr):
                    for col, fam in (("gain_t", "T"), ("gain_k", "K")):
                        nm = {"0": "Zero", "1-2": "One", "3-9": "Few", "10+": "Many"}[lab]
                        mac[f"Rs{key[st]}{fam}{nn[n]}{nm}"] = (f"{rr.iloc[0][col]:+.1f}"
                                                           .replace("+", "$+$").replace("-", "$-$"))
        lines.append("\\addlinespace")
    tex = (HEAD + "\\begin{tabular}{lrrrrr}\n\\toprule\n"
           " & & \\multicolumn{2}{c}{All test inputs} & \\multicolumn{2}{c}{Exceptions} \\\\\n"
           "\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}\n"
           "Structure & $n$ & Student-$t$ & Kernel & Student-$t$ & Kernel \\\\\n\\midrule\n"
           + "\n".join(lines[:-1]) + "\n\\bottomrule\n\\end{tabular}\n")
    (ROOT / "paper" / "tables" / "hsmm_risk_sim.tex").write_text(tex)
    mac["RsReps"] = str(int(g.reps.max()))
    # how misleading are the parents of an exception? (population, no fitting)
    P = exception_population()
    P.to_csv(ROOT / "results" / "tables" / "risk_sim_exceptions.csv", index=False)
    inc = 100 * (P.crps_par < P.crps_root).mean()
    out = 100 * (P.crps_par_out < P.crps_root_out).mean()
    mac.update(RsMsExcN=f"{len(P):,}".replace(",", "{,}"), RsMsParIn=f"{inc:.0f}",
               RsMsParOut=f"{out:.0f}",
               RsMsParInMean=f"{100 * (P.dist_par < P.dist_root).mean():.0f}",
               RsMsParOutMean=f"{100 * (P.dist_par_out < P.dist_root_out).mean():.0f}")
    assert inc > 50 > out, (inc, out)                    # the statement of Appendix app:risk
    with open(ROOT / "paper" / "generated" / "hsmm_risk_sim.tex", "w") as f:
        f.write("% Generated by experiments/hsmm_risk_sim.py -- do not edit by hand.\n")
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(tex)
    for k, v in mac.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "run":
        run(int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4)
    elif cmd == "merge":
        merge()
    else:
        tables()
