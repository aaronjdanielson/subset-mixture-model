"""
Worked example for the hierarchical SMM paper (paper/hsmm_paper.tex, Sec. 4).

Picks ONE held-out NBA game by an outcome-free rule, fits H-SMM with kernel cells
(H-SMM-K; bandwidth and gamma by the paired one-standard-error rule on validation
CRPS, as in the benchmarks), its root-pooled counterpart SMM-K, and H-SMM with
Student-t cells for comparison. The H-SMM-K predictive distribution is

    p(y | x) = r(x) p_0(y) + sum_i a_i(x) phi_h(y - y_i),   r(x) + sum_i a_i(x) = 1,

so the forecast is decomposed into contributions of training games, grouped by the
features each game shares with the input, and the share r(x) of the Student-t root.
The predictive mean is sum_i A_i(x) y_i with A_i = a_i + r / n (root located at the
training mean). Also summarizes the decomposition over every held-out game.

Selection rule (fixed before looking at any outcome): among held-out games played
on a Friday whose home-visitor pairing met at least twice in the training seasons,
take the game whose H-SMM-K forecast has the median effective number of contributing
games (ESS = 1 / sum_i A_i^2); ties broken by test-row order.

Writes
  results/figures/hsmm_worked_example.(pdf|png)
  results/tables/hsmm_worked_example_groups.csv
  results/tables/hsmm_provenance_summary.csv
  paper/generated/hsmm_example.tex     (LaTeX macros used by the paper text)
Run:  python experiments/hsmm_worked_example.py
"""

import sys
import pathlib

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import experiments.ompfix  # noqa: F401  (LightGBM before torch)
import numpy as np
import pandas as pd
experiments.ompfix.pin_torch()
from scipy.stats import norm, t as student_t

from smm import HRSMM, HierarchicalCellConfig
from smm.kernel_smm import KernelSMM
from experiments import datasets as D

SEED = 42
GAMMAS = (0.0, 0.5, 1.0)
FRIDAY = 4                                     # pandas day_of_week: Monday = 0
SHORT = {"home_team": "home team", "visitor_team": "visitor", "arena_name": "arena",
         "start_hour": "start hour", "day_of_week": "weekday", "month": "month"}
INK, MUTED, GRID, OTHER = "#1f1f1f", "#6b6b6b", "#e6e6e6", "#c4c4c4"
SERIES = ["#257de0", "#f47230", "#00b894"]     # validated categorical slots 1-3
ROOTC = "#f2a600"                              # slot 4: the Student-t root


def raw_split(name, split):
    """Raw rows aligned with datasets.load_splits (same dropna on the model columns)."""
    cfg = D.DATASETS[name]
    keep = cfg["cat_cols"] + [cfg["target"]]
    f = cfg.get("val_file", "val.csv") if split == "val" else f"{split}.csv"
    df = pd.read_csv(D.DATA_DIR / name / f)
    return df[df[keep].notna().all(axis=1)].reset_index(drop=True)


def fit_tcells(tr, va, cat, tgt):
    kw = {**D.SMM_DEFAULTS, "laplace": False, "seed": SEED}
    yva = va[tgt].to_numpy(float)
    best = (np.inf, None)
    for g in GAMMAS:
        m = HRSMM(cat, tgt, hierarchy=HierarchicalCellConfig(order_gamma=g), **kw).fit(tr, va)
        v = m.nll(va, yva)
        if v < best[0]:
            best = (v, m)
    return best[1]


def group_label(feats):
    return "no shared features" if not feats else "same " + ", ".join(SHORT[f] for f in feats)


def fmt_int(x):
    return f"{int(round(x)):,}"


def fmt_share(x):
    """Percent with one decimal; shares below 0.05% are reported as below 0.1%."""
    return "<0.1%" if x < 0.0005 else f"{100 * x:.1f}%"


def mixture_moments(m, row):
    """Predictive mean, within-subset and between-subset variance of the H-SMM-K mixture."""
    Xq = m._codes(row)
    st = m._pattern_stats(Xq, None, [])
    rec = m._recursion(st, m.h_, m.gamma_)
    w, _ = m._mix_weights(rec, m.pi_)
    M, E2 = rec["M"][0, 1:], rec["E2"][0, 1:]
    ok = rec["obs"][0, 1:]
    mean = np.sum(w[0, ok] * M[ok])
    within = np.sum(w[0, ok] * (E2[ok] - M[ok] ** 2))
    between = np.sum(w[0, ok] * (M[ok] - mean) ** 2)
    return mean, within, between


def main():
    name = "nba"
    cat, tgt = D.DATASETS[name]["cat_cols"], D.DATASETS[name]["target"]
    tr, va, te = D.load_splits(name)
    raw_tr, raw_te = raw_split(name, "train"), raw_split(name, "test")
    assert len(raw_te) == len(te) and (raw_te[tgt].values == te[tgt].values).all()

    kh = KernelSMM(cat, tgt, hierarchical=True, seed=SEED).fit(tr, va)
    kg = KernelSMM(cat, tgt, hierarchical=False, seed=SEED).fit(tr, va, cache=kh.cache_)
    tc = fit_tcells(tr, va, cat, tgt)
    n, y_tr = len(tr), kh.ytr_
    ybar = float(y_tr.mean())

    # --- decomposition over every held-out game (no outcomes used) ----------- #
    a_all, r_all = kh.observation_weights(te)
    _, rg_all = kg.observation_weights(te)
    k_shared = np.zeros_like(a_all, dtype=int)
    codes_all = kh._pattern_codes(kh._codes(te))
    for d in range(kh.D_):
        k_shared += (codes_all >> d) & 1
    A_all = a_all + r_all[:, None] / n                          # mean weights
    As = -np.sort(-A_all, axis=1)
    P = pd.DataFrame(dict(test_row=np.arange(len(te)), ess=1 / np.sum(A_all ** 2, axis=1),
                          top10=As[:, :10].sum(1), top100=As[:, :100].sum(1),
                          root_hier=r_all, root_glob=rg_all,
                          share_ge4=(a_all * (k_shared >= 4)).sum(1)))
    (ROOT / "results" / "tables").mkdir(parents=True, exist_ok=True)
    P.to_csv(ROOT / "results" / "tables" / "hsmm_provenance_summary.csv", index=False)

    # --- outcome-free selection rule ----------------------------------------- #
    pair_n = tr.groupby(["home_team", "visitor_team"]).size()
    meetings = np.array([pair_n.get((h, v), 0) for h, v in zip(te.home_team, te.visitor_team)])
    elig = np.where((te.day_of_week.to_numpy() == FRIDAY) & (meetings >= 2))[0]
    e = P.set_index("test_row").loc[elig, "ess"].sort_values(kind="stable")
    i = int(e.index[(len(e) - 1) // 2])
    row = te.iloc[[i]]; g = raw_te.iloc[i]; y_true = float(te[tgt].iloc[i])
    a, r = a_all[i], float(r_all[i])

    # --- forecast, interval, variance pieces ---------------------------------- #
    metrics, rr = kh.score(row)
    mean_k = float(rr["mean"][0]); lo_k, hi_k = float(rr["lo"][0]), float(rr["hi"][0])
    m_chk, within, between = mixture_moments(kh, row)
    assert abs(m_chk - mean_k) < 1e-6 * abs(mean_k)
    loc0, sc20, nu0 = kh._root_student(np.array([n]), np.array([y_tr.sum()]),
                                       np.array([(y_tr ** 2).sum()]))
    e2 = a @ (y_tr ** 2 + kh.h_ ** 2) + r * (sc20[0] * nu0 / (nu0 - 2) + loc0[0] ** 2)
    sd_k = float(np.sqrt(e2 - mean_k ** 2))
    t_lo, t_hi = tc.interval(row, level=0.95)
    t_mean = float(tc.predict(row)[0])

    # --- groups of training games by shared features -------------------------- #
    pat = codes_all[i]
    feats = [tuple(c for d, c in enumerate(cat) if p & (1 << d)) for p in range(1 << kh.D_)]
    G = pd.DataFrame({"pattern": pat, "a": a, "y": y_tr})
    groups = (G.groupby("pattern")
              .apply(lambda d: pd.Series({"rows": len(d), "weight": d.a.sum(),
                                          "mean_y": d.y.mean(),
                                          "contribution": (d.a * (d.y - ybar)).sum()}),
                     include_groups=False)
              .reset_index())
    groups["rows"] = groups["rows"].astype(int)
    groups["label"] = [group_label(feats[p]) for p in groups.pattern]
    groups = groups.sort_values("weight", ascending=False).reset_index(drop=True)
    assert abs(ybar + groups.contribution.sum() + r * (loc0[0] - ybar) - mean_k) < 1e-6 * mean_k
    groups.drop(columns="pattern").to_csv(
        ROOT / "results" / "tables" / "hsmm_worked_example_groups.csv", index=False)
    prev = tr[(tr.home_team == row.home_team.iloc[0]) & (tr.visitor_team == row.visitor_team.iloc[0])]

    # --- figure --------------------------------------------------------------- #
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "font.family": "serif"})
    fig = plt.figure(figsize=(6.6, 5.8))
    ax1 = fig.add_axes([0.09, 0.62, 0.88, 0.32])
    ax2 = fig.add_axes([0.385, 0.08, 0.47, 0.42])

    grid = np.linspace(min(lo_k, float(t_lo[0])) - 2.5 * sd_k, max(hi_k, float(t_hi[0])) + 1.5 * sd_k, 800)
    K = norm.pdf((grid[:, None] - y_tr[None, :]) / kh.h_) / kh.h_     # grid x n
    top = groups.head(3)
    layers, labs, cols = [], [], []
    rest_mask = np.ones(n, bool)
    for j, rr_ in enumerate(top.itertuples()):
        mask = pat == rr_.pattern
        rest_mask &= ~mask
        layers.append(K[:, mask] @ a[mask]); labs.append(rr_.label); cols.append(SERIES[j])
    layers.append(K[:, rest_mask] @ a[rest_mask]); labs.append("all other training games"); cols.append(OTHER)
    root_d = r * student_t.pdf(grid, nu0, loc0[0], np.sqrt(sc20[0]))
    layers.append(root_d); labs.append(f"Student-$t$ root ({fmt_share(r)})"); cols.append(ROOTC)
    scale = 1e4
    ax1.stackplot(grid, *[l * scale for l in layers], colors=cols, labels=labs, lw=0)
    total = np.sum(layers, axis=0) * scale
    ct = tc.predictor_._components(tc._prep(row))
    dens_t = (ct["tilde"][0][None, :] * student_t.pdf(
        (grid[:, None] - ct["loc"][0]) / np.sqrt(ct["scale2"][0]), ct["df"][0]) / np.sqrt(ct["scale2"][0])).sum(1)
    ax1.plot(grid, dens_t * scale, color=INK, lw=1.1, ls="--", label="H-SMM, Student-$t$ cells")
    peak = max(total.max(), dens_t.max() * scale)
    ax1.set_ylim(0, peak * 1.30)
    act_side = "left" if y_true >= mean_k else "right"                # labels on opposite sides
    for xv, txt, ls, ha in ((y_true, f" actual {fmt_int(y_true)} ", "-", act_side),
                            (mean_k, f" forecast {fmt_int(mean_k)} ", ":",
                             "right" if act_side == "left" else "left")):
        ax1.axvline(xv, color=INK, lw=0.9, ls=ls)
        ax1.text(xv, peak * 1.26, txt, ha=ha, va="top", fontsize=7.2,
                 color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=0.6))
    ax1.set_xlabel("Attendance (fans)"); ax1.set_ylabel("Density ($\\times 10^{-4}$)")
    ax1.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax1.legend(frameon=False, fontsize=6.6, loc="upper left", ncol=1)
    ax1.set_title("(a) Predictive distribution of H-SMM-K, by source", fontsize=9, loc="left", color=INK)

    t7 = groups.head(7)
    rest = groups.iloc[7:]
    labels = list(t7.label) + [f"all other training games ({len(rest)} groups)", "Student-$t$ root"]
    contrib = list(t7.contribution) + [rest.contribution.sum(), r * (loc0[0] - ybar)]
    weight = list(t7.weight) + [rest.weight.sum(), r]
    nrows = [f"{x:,}" for x in t7.rows] + [f"{int(rest.rows.sum()):,}", "--"]
    bcols = SERIES + [OTHER] * (len(t7) - 3) + [OTHER, ROOTC]
    ypos = np.arange(len(labels))[::-1]
    ax2.barh(ypos, contrib, color=bcols, height=0.62)
    ax2.axvline(0, color=MUTED, lw=0.8)
    span = max(abs(min(contrib)), abs(max(contrib)), 1.0)
    ax2.set_xlim(-1.12 * span, 1.12 * span)
    ax2.text(1.02, ypos.max() + 0.8, "weight · games", transform=ax2.get_yaxis_transform(),
             fontsize=6.8, color=MUTED, va="center")
    for yy, w, nr in zip(ypos, weight, nrows):
        ax2.text(1.02, yy, f"{fmt_share(w)} · {nr}", transform=ax2.get_yaxis_transform(),
                 va="center", ha="left", fontsize=6.8, color=MUTED)
    ax2.set_yticks(ypos); ax2.set_yticklabels(labels, fontsize=7)
    ax2.set_xlabel("Contribution to the forecast mean, relative to the training mean (fans)")
    ax2.set_ylim(-0.6, ypos.max() + 1.2)
    ax2.text(-0.02, 1.07, "(b) Contributions to the forecast mean", transform=ax2.transAxes,
             fontsize=9, color=INK, ha="right", va="bottom")
    for ax in (ax1, ax2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=0.6); ax.set_axisbelow(True)
    (ROOT / "results" / "figures").mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / "figures" / f"hsmm_worked_example.{ext}", dpi=200, bbox_inches="tight")

    # --- LaTeX macros ----------------------------------------------------------- #
    date = pd.Timestamp(g["date_game"])
    mac = {
        "ExDate": date.strftime("%B %-d, %Y"), "ExWeekday": date.strftime("%A"),
        "ExHome": g["home_team_name"], "ExVisitor": g["visitor_team_name"], "ExArena": g["arena_name"],
        "ExStart": str(g["game_start_time"]).replace("p", " p.m."),
        "ExMeetings": str(len(prev)), "ExMeetingsMean": fmt_int(prev[tgt].mean()),
        "ExActual": fmt_int(y_true), "ExBaseline": fmt_int(ybar),
        "ExMean": fmt_int(mean_k), "ExLo": fmt_int(lo_k), "ExHi": fmt_int(hi_k),
        "ExSD": fmt_int(sd_k), "ExShift": fmt_int(mean_k - ybar),
        "ExShiftAbs": fmt_int(abs(mean_k - ybar)),
        "ExShiftDir": "below" if mean_k < ybar else "above",
        "ExCloser": "closer to" if abs(mean_k - y_true) < abs(t_mean - y_true) else "farther from",
        "ExBetweenShare": f"{100 * between / (within + between):.0f}",
        "ExTMean": fmt_int(t_mean), "ExTLo": fmt_int(t_lo[0]), "ExTHi": fmt_int(t_hi[0]),
        "ExESS": f"{P.loc[i, 'ess']:.0f}",
        "ExRoot": ("less than 0.1\\%" if r < 0.0005 else f"{100 * r:.1f}\\%"),
        "ExRootGlob": f"{100 * P.loc[i, 'root_glob']:.1f}",
        "ExTopTen": f"{100 * P.loc[i, 'top10']:.0f}", "ExNGroups": str(len(groups)),
        "ExNTrain": fmt_int(n), "ExGamma": f"{kh.gamma_:g}", "ExHmult": f"{kh.h_mult_:g}",
        "ExH": fmt_int(kh.h_), "ExNEligible": str(len(elig)), "NTest": fmt_int(len(te)),
        "PopESSMed": f"{P.ess.median():.0f}", "PopESSlo": f"{P.ess.quantile(.25):.0f}",
        "PopESShi": f"{P.ess.quantile(.75):.0f}", "PopTopHundred": f"{100 * P.top100.median():.0f}",
        "PopTopTen": f"{100 * P.top10.median():.0f}",
        "PopRootHier": f"{100 * P.root_hier.median():.1f}",
        "PopRootHierlo": f"{100 * P.root_hier.quantile(.25):.1f}",
        "PopRootHierhi": f"{100 * P.root_hier.quantile(.75):.1f}",
        "PopRootHierNinetyNine": f"{100 * P.root_hier.quantile(.99):.1f}",
        "PopRootHierMax": f"{100 * P.root_hier.max():.1f}",
        "PopRootGlob": f"{100 * P.root_glob.median():.1f}",
        "PopRootGloblo": f"{100 * P.root_glob.quantile(.25):.1f}",
        "PopRootGlobhi": f"{100 * P.root_glob.quantile(.75):.1f}",
        "PopShareGeFour": f"{100 * P.share_ge4.median():.0f}",
    }
    home_att = tr[tr.home_team == row.home_team.iloc[0]][tgt].value_counts()
    mac.update({"ExHomeGames": str(int(home_att.sum())),
                "ExModeA": fmt_int(home_att.index[0]), "ExModeAn": str(int(home_att.iloc[0])),
                "ExModeB": fmt_int(home_att.index[1]), "ExModeBn": str(int(home_att.iloc[1])),
                "ExModeShare": f"{100 * home_att.iloc[:2].sum() / home_att.sum():.0f}"})
    big = groups.iloc[[int(np.argmax(np.abs(groups.contribution.to_numpy())))]]
    for L, rr_ in zip("ABCX", list(top.itertuples()) + list(big.itertuples())):
        mac[f"ExG{L}label"] = rr_.label
        mac[f"ExG{L}rows"] = str(rr_.rows)
        mac[f"ExG{L}weight"] = f"{100 * rr_.weight:.0f}"
        mac[f"ExG{L}mean"] = fmt_int(rr_.mean_y)
        mac[f"ExG{L}contrib"] = ("$+$" if rr_.contribution > 0 else "$-$") + fmt_int(abs(rr_.contribution))
        mac[f"ExG{L}games"] = "a single earlier game" if rr_.rows == 1 else f"{rr_.rows} earlier games"
        mac[f"ExG{L}drew"] = "drew" if rr_.rows == 1 else "averaged"
    gen = ROOT / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    with open(gen / "hsmm_example.tex", "w") as f:
        f.write("% Generated by experiments/hsmm_worked_example.py -- do not edit by hand.\n")
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k}}}{{{str(v).replace('&', chr(92) + '&')}}}\n")
    print(f"selected test row {i} of {len(elig)} eligible; gamma={kh.gamma_} h/h0={kh.h_mult_}")
    for k, v in mac.items():
        print(f"  {k} = {v}")
    print(groups.drop(columns="pattern").head(10).round(3).to_string())


if __name__ == "__main__":
    main()
