"""
Worked example for the hierarchical SMM paper (paper/hsmm_paper.tex, Sec. 4).

Picks ONE held-out NBA game by an outcome-free rule, fits H-SMM with kernel cells
(H-SMM-K; bandwidth and gamma by the paired one-standard-error rule on validation
CRPS, as in the benchmarks), its root-pooled counterpart SMM-K, and H-SMM with
Student-t cells for comparison. The H-SMM-K predictive distribution is

    p(y | x) = r(x) p_0(y) + sum_i a_i(x) phi_h(y - y_i),   r(x) + sum_i a_i(x) = 1,

so the forecast is decomposed into contributions of training games, grouped by the
features each game shares with the input, and the share r(x) of the Student-t root.
The home team's training games are also split at the change in its recorded sellout
attendance (the features record no season), and both panels of the figure are colored
by that period.
The predictive mean is sum_i A_i(x) y_i with A_i = a_i + r / n (root located at the
training mean). Also summarizes the decomposition over every held-out game.

Selection rule (fixed before looking at any outcome): among held-out games played
on a Friday whose home-visitor pairing met at least twice in the training seasons,
take the game whose H-SMM-K forecast has the median effective number of contributing
games (ESS = 1 / sum_i A_i^2); ties broken by test-row order.

Writes
  results/figures/hsmm_worked_example.(pdf|png)
  results/figures/hsmm_friday_lattice.(pdf|png)  (Figure fig:lattice: the recursion over
      home team, visitor and weekday, drawn from the fit by draw_lattice)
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
TEXTWIDTH_IN = 372 / 72.27                     # \textwidth of sn-jnl (372 pt) in inches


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

    # --- parent pooling of the home-visitor cell (Figure fig:parent-pooling) ---- #
    st_q = kh._pattern_stats(kh._codes(row), None, [])
    rec_q = kh._recursion(st_q, kh.h_, kh.gamma_)
    bit = {c: 1 << d for d, c in enumerate(cat)}
    cell = bit["home_team"] | bit["visitor_team"]
    par, w_par = rec_q["omega"][cell]
    p_home, p_vis = cell ^ bit["visitor_team"], cell ^ bit["home_team"]
    w_of = {p: float(w_par[0, j]) for j, p in enumerate(par)}
    N_q, SY_q = st_q["N"][0], st_q["SY"][0]
    M_q = rec_q["M"][0]
    lam_u = float(rec_q["lam"][0, cell])
    mbar_u = w_of[p_home] * M_q[p_home] + w_of[p_vis] * M_q[p_vis]
    pair_y = tr[(tr.home_team == row.home_team.iloc[0]) &
                (tr.visitor_team == row.visitor_team.iloc[0])][tgt]
    assert N_q[cell] == len(pair_y) and abs(SY_q[cell] / N_q[cell] - pair_y.mean()) < 1e-6
    assert abs(lam_u - kh.kappa1 * np.exp(kh.gamma_) / (N_q[cell] + kh.kappa1 * np.exp(kh.gamma_))) < 1e-12
    assert abs((1 - lam_u) * SY_q[cell] / N_q[cell] + lam_u * mbar_u - M_q[cell]) < 1e-6 * M_q[cell]
    sd_of = lambda p: float(np.sqrt(rec_q["E2"][0, p] - M_q[p] ** 2))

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

    # --- recorded-sellout periods of the home team ----------------------------- #
    # The home team's two most frequent training attendances are sellout records
    # of two periods (the features record no season). Training games of the home
    # team are split at the change; the split uses training dates only.
    assert len(raw_tr) == n and (raw_tr[tgt].to_numpy(float) == y_tr).all()
    home_mask = (tr.home_team == row.home_team.iloc[0]).to_numpy()
    home_att = tr[home_mask][tgt].value_counts()
    dates = pd.to_datetime(raw_tr["date_game"]).to_numpy()
    (v_old, d_old), (v_new, d_new) = sorted(
        [(v, dates[home_mask & (y_tr == v)]) for v in home_att.index[:2]], key=lambda t: t[1].min())
    last_old, first_new = pd.Timestamp(d_old.max()), pd.Timestamp(d_new.min())
    assert last_old < first_new, "the two most frequent home attendances overlap in time"
    between_home = home_mask & (dates > d_old.max()) & (dates < d_new.min())
    assert not between_home.any(), "home games between the last old and first new sellout record"
    later = pd.concat([raw_split(name, "val"), raw_te])
    later = later[later.home_team_name == g["home_team_name"]]
    assert (later[tgt] != v_old).all(), "old sellout figure recurs after the change"
    eras = {"pre": home_mask & (dates <= d_old.max()), "post": home_mask & (dates >= d_new.min()),
            "other": ~home_mask}
    era_share = {k: float(a[m].sum()) for k, m in eras.items()}
    era_pull = {k: float(np.sum(a[m] * (y_tr[m] - v_new))) for k, m in eras.items()}
    assert abs(sum(era_pull.values()) + r * (loc0[0] - v_new) - (mean_k - v_new)) < 1e-6 * mean_k
    short = g["home_team_name"]
    fmt_day = lambda d: d.strftime("%b. %-d, %Y").replace("May.", "May")
    era_lab = {"pre": f"{short} home games\nthrough {fmt_day(last_old)}",
               "post": f"{short} home games\nfrom {fmt_day(first_new)}",
               "other": "games of other home teams"}
    era_col = {"pre": SERIES[0], "post": SERIES[1], "other": OTHER}

    # --- figure --------------------------------------------------------------- #
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": INK, "font.family": "serif",
                         "mathtext.fontset": "dejavuserif"})
    fig = plt.figure(figsize=(6.6, 5.8))
    ax1 = fig.add_axes([0.09, 0.62, 0.88, 0.32])
    ax2 = fig.add_axes([0.385, 0.08, 0.47, 0.42])

    grid = np.linspace(min(lo_k, float(t_lo[0])) - 2.5 * sd_k, max(hi_k, float(t_hi[0])) + 1.5 * sd_k, 800)
    K = norm.pdf((grid[:, None] - y_tr[None, :]) / kh.h_) / kh.h_     # grid x n
    top = groups.head(3)
    layers, labs, cols = [], [], []
    for k, m in eras.items():
        layers.append(K[:, m] @ a[m]); labs.append(f"{era_lab[k]} ({fmt_share(era_share[k])})")
        cols.append(era_col[k])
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
    ax1.set_title("(a) Predictive distribution of H-SMM-K, by period of the training games",
                  fontsize=9, loc="left", color=INK)

    t7 = groups.head(7)
    rest = groups.iloc[7:]
    labels = list(t7.label) + [f"all other training games ({len(rest)} groups)", "Student-$t$ root"]
    contrib = list(t7.contribution) + [rest.contribution.sum(), r * (loc0[0] - ybar)]
    weight = list(t7.weight) + [rest.weight.sum(), r]
    nrows = [f"{x:,}" for x in t7.rows] + [f"{int(rest.rows.sum()):,}", "--"]
    ypos = np.arange(len(labels))[::-1]
    # each group's contribution split by period; positive parts stack rightwards from 0,
    # negative parts leftwards (segments sum to the group's contribution)
    members = [pat == p for p in t7.pattern] + [~np.isin(pat, t7.pattern.to_numpy())]
    seg = np.array([[np.sum(a[mem & m] * (y_tr[mem & m] - ybar)) for m in eras.values()]
                    for mem in members])                             # groups x periods
    assert np.allclose(seg.sum(1), contrib[:-1])
    seg_ends = []
    for yy, row_c in zip(ypos[:-1], seg):
        pos = neg = 0.0
        for k, c in zip(eras, row_c):
            ax2.barh(yy, abs(c), left=pos if c >= 0 else neg + c, color=era_col[k],
                     height=0.62, edgecolor="white", linewidth=0.6)
            pos, neg = (pos + c, neg) if c >= 0 else (pos, neg + c)
        seg_ends += [pos, neg]
    ax2.barh(ypos[-1], contrib[-1], color=ROOTC, height=0.62)
    ax2.axvline(0, color=MUTED, lw=0.8)
    span = max(abs(min(seg_ends + contrib)), abs(max(seg_ends + contrib)), 1.0)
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
    mac.update({"ExCellN": str(int(N_q[cell])), "ExCellMean": fmt_int(SY_q[cell] / N_q[cell]),
                "ExLambda": f"{lam_u:.3f}", "ExLambdaPct": f"{100 * lam_u:.1f}",
                "ExOneMinusLambdaPct": f"{100 * (1 - lam_u):.1f}",
                "ExHomeN": fmt_int(N_q[p_home]), "ExHomeLoc": fmt_int(M_q[p_home]),
                "ExHomeSD": fmt_int(sd_of(p_home)), "ExHomeOmega": f"{w_of[p_home]:.2f}",
                "ExVisN": fmt_int(N_q[p_vis]), "ExVisLoc": fmt_int(M_q[p_vis]),
                "ExVisSD": fmt_int(sd_of(p_vis)), "ExVisOmega": f"{w_of[p_vis]:.2f}",
                "ExPooledLoc": fmt_int(mbar_u), "ExCellLoc": fmt_int(M_q[cell]),
                "ExRootLoc": fmt_int(M_q[0]), "ExRootSD": fmt_int(sd_of(0))})
    # lattice over home team (H), visitor (V) and weekday (F) for Figure fig:lattice;
    # a cell's parents drop one of its own features, so these 8 cells are the full
    # pooling path of the three-feature cell. Numbers use {,} so they work in math mode.
    assert int(row.day_of_week.iloc[0]) == FRIDAY
    lat = {"H": bit["home_team"], "V": bit["visitor_team"], "F": bit["day_of_week"]}
    lat.update({"HV": lat["H"] | lat["V"], "HF": lat["H"] | lat["F"], "VF": lat["V"] | lat["F"]})
    lat["HVF"] = lat["HV"] | lat["F"]
    inv = {v: k for k, v in lat.items()}
    num = lambda x: fmt_int(x).replace(",", "{,}")
    lam_pct = lambda x: f"{100 * x:.2f}" if 100 * x < 1 else f"{100 * x:.1f}"
    for k, m_ in lat.items():
        mac.update({f"Lat{k}n": num(N_q[m_]), f"Lat{k}lam": lam_pct(rec_q["lam"][0, m_]),
                    f"Lat{k}m": num(M_q[m_])})
    for child in ("HV", "HF", "VF", "HVF"):
        ps, w_ = rec_q["omega"][lat[child]]
        assert {inv[p] for p in ps} == {child.replace(c, "") for c in child}
        for j, p in enumerate(ps):
            mac[f"LatW{inv[p]}to{child}"] = f"{100 * w_[0, j]:.1f}"
    hvf = lat["HVF"]
    ps, w_ = rec_q["omega"][hvf]
    pbar = sum(w_[0, j] * M_q[p] for j, p in enumerate(ps))
    lam3 = float(rec_q["lam"][0, hvf])
    assert abs((1 - lam3) * SY_q[hvf] / N_q[hvf] + lam3 * pbar - M_q[hvf]) < 1e-6 * M_q[hvf]
    mac.update({"LatRootn": num(N_q[0]), "LatRootm": num(M_q[0]),
                "LatHVFybar": f"{SY_q[hvf] / N_q[hvf]:,.1f}".replace(",", "{,}"),
                "LatHVFown": f"{1 - lam3:.3f}", "LatHVFfrac": f"{lam3:.3f}", "LatHVFpar": num(pbar),
                "ExHomeShort": g["home_team_name"].split()[-1],
                "ExVisShort": g["visitor_team_name"].split()[-1]})
    pct = lambda x: f"{100 * x:.0f}"
    mac.update({"ExOldSellout": fmt_int(v_old), "ExNewSellout": fmt_int(v_new),
                "ExOldLast": last_old.strftime("%B %-d, %Y"),
                "ExNewFirst": first_new.strftime("%B %-d, %Y"),
                "ExPreGames": str(int(eras["pre"].sum())), "ExPostGames": str(int(eras["post"].sum())),
                "ExPreShare": pct(era_share["pre"]), "ExPostShare": pct(era_share["post"]),
                "ExOtherShare": pct(era_share["other"]),
                "ExGap": fmt_int(abs(mean_k - v_new)), "ExPrePull": fmt_int(abs(era_pull["pre"])),
                "ExPostPull": fmt_int(abs(era_pull["post"])),
                "ExOtherPull": fmt_int(abs(era_pull["other"]))})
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

    # --- Figure fig:lattice: the recursion over home team, visitor and weekday --- #
    home_s, vis_s, day_s = mac["ExHomeShort"], mac["ExVisShort"], mac["ExWeekday"]
    nodes = {}
    for k, m_ in lat.items():
        ps, w_ = rec_q["omega"][m_]                  # one-feature cells: the root (mask 0)
        nodes[k] = dict(order=len(k), label=cell_phrase(k, home_s, vis_s, day_s),
                        n=int(N_q[m_]), lam=float(rec_q["lam"][0, m_]), m=float(M_q[m_]),
                        parents=[(inv.get(p, "root"), float(w_[0, j])) for j, p in enumerate(ps)])
    for k, v in nodes.items():                       # the parents are the drop-one cells
        assert {p for p, _ in v["parents"]} == ({k.replace(c, "") for c in k} if len(k) > 1
                                                  else {"root"})
        assert abs(sum(w for _, w in v["parents"]) - 1) < 1e-9
    draw_lattice(nodes, dict(n=int(N_q[0]), m=float(M_q[0])), ["H", "F", "V"],
                 dict(lam=lam3, n=int(N_q[hvf]), ybar=SY_q[hvf] / N_q[hvf], pbar=pbar, m=M_q[hvf]),
                 "hsmm_friday_lattice")


def cell_phrase(feats, home, vis, day):
    """Plain-language name of the cell of the example game over `feats` (a subset of
    {"H", "V", "F"}: home team, visitor, weekday)."""
    H, V, F = ("H" in feats), ("V" in feats), ("F" in feats)
    if H and V:
        base = f"{vis} at {home}"
    elif H:
        base = f"{home} at home"
    elif V:
        base = f"{vis} away" if F else f"{vis} on the road"
    else:
        return f"All {day} games"
    if F:
        return f"{base} on {day}s"
    return base + (", any day" if H and V else "")


def draw_lattice(nodes, root, first_row, decomposition, stem):
    """Figure fig:lattice, drawn from the fitted recursion.

    nodes: key -> dict(order, label, n, lam, m, parents=[(parent key or "root", omega)]).
    Rows are the orders. The first row is in the order `first_row`; every later cell is
    placed by the barycenter of its parents (the usual layered-drawing heuristic), and
    each row is spread across the width. One arrow per parent-child pair, labelled by
    the parent weight omega, with line width proportional to omega."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
    from matplotlib.path import Path
    import matplotlib.patheffects as pe

    W, Hfig = TEXTWIDTH_IN, 4.08                     # drawn at print size: no scaling in LaTeX
    bw, bh, gap = 1.62, 0.44, 0.22                   # box size, anchor spacing (inches)
    row_y = {0: 0.18, 1: 0.84, 2: 1.86, 3: 2.88}     # box centres, measured down from the top
    fig = plt.figure(figsize=(W, Hfig))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W); ax.set_ylim(Hfig, 0); ax.axis("off")

    # --- layout ------------------------------------------------------------------ #
    pos = {"root": (W / 2, row_y[0])}
    for k in sorted({v["order"] for v in nodes.values()}):
        row = [key for key in nodes if nodes[key]["order"] == k]
        if k == 1:
            row = sorted(row, key=first_row.index)
        else:
            row = sorted(row, key=lambda key: np.mean([pos[p][0] for p, _ in nodes[key]["parents"]]))
        for j, key in enumerate(row):
            pos[key] = (W * (j + 0.5) / len(row), row_y[k])

    # --- edges ------------------------------------------------------------------- #
    edges = [(p, key, w) for key, v in nodes.items() for p, w in v["parents"]]
    out_x, in_x = {}, {}
    for p in pos:                                    # spread anchors along box edges,
        es = sorted([e for e in edges if e[0] == p], key=lambda e: pos[e[1]][0])
        for j, e in enumerate(es):                   # in the order of the other ends
            out_x[e] = pos[p][0] + (j - (len(es) - 1) / 2) * (0.5 if p == "root" else gap)
    for c in nodes:
        es = sorted([e for e in edges if e[1] == c], key=lambda e: pos[e[0]][0])
        for j, e in enumerate(es):
            in_x[e] = pos[c][0] + (j - (len(es) - 1) / 2) * gap
    root_h = 0.24
    for e in edges:
        p, c, w = e
        x0, y0 = out_x[e], pos[p][1] + (root_h if p == "root" else bh) / 2
        x1, y1 = in_x[e], pos[c][1] - bh / 2 - 0.02
        dy = y1 - y0
        verts = [(x0, y0), (x0, y0 + 0.5 * dy), (x1, y1 - 0.5 * dy), (x1, y1)]
        lw = 0.4 + 1.5 * w
        arrow = FancyArrowPatch(path=Path(verts, [Path.MOVETO] + [Path.CURVE4] * 3),
                                arrowstyle="-|>", mutation_scale=6, lw=lw, color=MUTED,
                                zorder=1, shrinkA=0, shrinkB=0)
        arrow.set_path_effects([pe.withStroke(linewidth=lw + 2.2, foreground="white")])
        ax.add_patch(arrow)
        if p != "root":                              # the root is the only parent of its children
            t = 0.70                                 # label near the child, away from crossings
            b = [(1 - t) ** 3, 3 * (1 - t) ** 2 * t, 3 * (1 - t) * t ** 2, t ** 3]
            lx, ly = (sum(bi * v[i] for bi, v in zip(b, verts)) for i in (0, 1))
            ax.text(lx, ly, f"{100 * w:.1f}%", ha="center", va="center", fontsize=6.5, color=INK,
                    zorder=3, bbox=dict(facecolor="white", edgecolor="none", pad=0.8))

    # --- boxes ------------------------------------------------------------------- #
    x, y = pos["root"]
    ax.add_patch(FancyBboxPatch((x - 1.25, y - root_h / 2), 2.5, root_h, zorder=2,
                                boxstyle="round,pad=0,rounding_size=0.05",
                                facecolor="#f4f4f4", edgecolor=OTHER, lw=0.6))
    ax.text(x, y, f"All {root['n']:,} training games    $m_0$ = {root['m']:,.0f}",
            ha="center", va="center", fontsize=7.2, color=INK, zorder=3)
    target = max(nodes, key=lambda key: nodes[key]["order"])
    for key, v in nodes.items():
        x, y = pos[key]
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, zorder=2,
                                    boxstyle="round,pad=0,rounding_size=0.05",
                                    facecolor="#f4f4f4" if key != target else "white",
                                    edgecolor=INK if key == target else OTHER,
                                    lw=1.1 if key == target else 0.6))
        lam = 100 * v["lam"]
        lam_s = f"{lam:.2f}" if lam < 1 else f"{lam:.1f}"
        ax.text(x, y - 0.125, v["label"], ha="center", va="center", fontsize=7.2,
                fontweight="bold", color=INK, zorder=3)
        ax.text(x, y + 0.015, f"$n$ = {v['n']:,}      $\\lambda$ = {lam_s}%", ha="center",
                va="center", fontsize=6.8, color=INK, zorder=3)
        ax.text(x, y + 0.135, f"$m$ = {v['m']:,.0f}", ha="center", va="center", fontsize=6.8,
                color=INK, zorder=3)

    # --- the bottom cell's location, as own games plus pooled parents ------------- #
    d = decomposition
    parts = [("$m$", None), ("=", None),
             (f"{1 - d['lam']:.3f} × {d['ybar']:,.1f}", f"its own {d['n']} games"), ("+", None),
             (f"{d['lam']:.3f} × {d['pbar']:,.0f}", "pooled parent location"), ("=", None),
             (f"{d['m']:,.0f}", None)]
    sep = 0.07                                       # space between the pieces (inches)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    texts = [ax.text(0, 0, s, fontsize=7.8, color=INK, va="baseline") for s, _ in parts]
    widths = []
    for t_ in texts:
        bb = t_.get_window_extent(rend)
        widths.append(inv.transform((bb.x1, 0))[0] - inv.transform((bb.x0, 0))[0])
    xc = pos[target][0] - (sum(widths) + sep * (len(parts) - 1)) / 2
    yb = pos[target][1] + bh / 2 + 0.30
    for (s, under), t_, w_ in zip(parts, texts, widths):
        t_.set_position((xc, yb))
        if under:
            ax.plot([xc + 0.02, xc + w_ - 0.02], [yb + 0.06] * 2, color=MUTED, lw=0.5)
            ax.text(xc + w_ / 2, yb + 0.16, under, ha="center", va="center", fontsize=6.4,
                    color=MUTED)
        xc += w_ + sep

    ax.plot([0.03, W - 0.03], [Hfig - 0.34] * 2, color=GRID, lw=0.5)
    for yk, key_text in ((Hfig - 0.22, "$n$  training games      $m$  cell location      "
                          "$\\lambda$  share of the location borrowed from the parents"),
                         (Hfig - 0.09, "$\\omega$  parent weight (arrow width proportional "
                          "to $\\omega$)")):
        ax.text(W / 2, yk, key_text, ha="center", va="center", fontsize=6.4, color=MUTED)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / "results" / "figures" / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    print(f"wrote results/figures/{stem}.pdf")


if __name__ == "__main__":
    main()
