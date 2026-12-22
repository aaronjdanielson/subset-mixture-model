"""
NBA Attendance with continuous predictors known before each game
(experiments/nba_continuous_features.py): how the subset mixture uses them after binning,
and what a flexible learner gains by using them directly.

Inputs (the paper's fixed temporal split)
  cat          the six categorical features of the paper
  small-bB     + recent_att and peak_att, each in B quantile bins of the training split
  full-bB      + all five continuous predictors in B bins
  small-raw    (comparators only) + recent_att and peak_att as numbers
  full-raw     (comparators only) + all five as numbers
  offset-cat   the six categorical features predicting attendance - recent_att (the training
               mean where recent_att is missing); the forecast is recent_att plus the forecast
               of the deviation, so recent attendance enters as an offset, not as a feature
Models
  H-SMM, SMM-global   Student-t cells, gamma selected by validation log score
                      (experiments/hsmm_benchmarks.py fit_arm)
  H-SMM-K, K-SMM-global  kernel cells, paired rule (smm.kernel_smm)
  CatBoost, LightGBM  residual Gaussian, and NGBoost (Normal), hyperparameters selected by
                      validation CRPS over the grids of experiments/tuned_baselines.py; binned
                      predictors enter as categories, as in experiments/hsmm_mixed.py
Scores: RMSE, CRPS, LS (log probability of the recorded attendance), Cov95.

Usage
  python experiments/hsmm_nba_continuous.py pilot [--workers 4]   one seed -> results/tables/nba_continuous/pilot/
  python experiments/hsmm_nba_continuous.py run [--workers 6]     ten seeds -> .../runs/ (resumable)
  python experiments/hsmm_nba_continuous.py offset [--workers 3]  only the offset-cat jobs of run
  python experiments/hsmm_nba_continuous.py five [--workers 4]    five predictors in 4 bins (H-SMM seed 42)
  python experiments/hsmm_nba_continuous.py merge                 -> manifest table nba_continuous
  python experiments/hsmm_nba_continuous.py tables                -> paper/tables/hsmm_nba_continuous.tex,
                                                                     paper/generated/hsmm_nba_continuous.tex
"""

import sys
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tables" / "nba_continuous"
TGT = "attendance"
BINS = (4, 8, 16)


def inputs(inp):
    """(categorical columns, numeric columns) of an input."""
    from experiments import datasets as D, nba_continuous_features as F
    cat = list(D.DATASETS["nba"]["cat_cols"])
    if inp in ("cat", "offset-cat"):
        return cat, []
    which, how = inp.split("-")
    cont = F.SMALL if which == "small" else F.CONT
    if how == "raw":
        return cat, list(cont)
    return cat + [f"{c}_{how}" for c in cont], []


def prepare(inp):
    """Splits, columns, target and the test offset of an input. For offset-cat the target is
    the deviation of attendance from recent_att (the training mean where recent_att is
    missing); the forecast of attendance is the offset plus the forecast of the deviation."""
    import numpy as np
    from experiments import nba_continuous_features as F
    tr, va, te = F.load_splits(bins=BINS)
    cat, num = inputs(inp)
    tgt, off = TGT, np.zeros(len(te))
    if inp.startswith("offset"):
        fill = float(tr[TGT].mean())
        for d in (tr, va, te):
            d["offset"] = d["recent_att"].fillna(fill)
            d["deviation"] = d[TGT] - d["offset"]
        tgt, off = "deviation", te["offset"].to_numpy(float)
    return tr, va, te, cat, num, tgt, off


def bins_for(y, off):
    """Recorded interval of attendance y + off, expressed for the target y."""
    from experiments import datasets as D
    lo, hi = D.recorded_interval("nba", y + off)
    return lo - off, hi - off


def score(pred, y, off):
    """Scores of attendance. Every score is unchanged by the shift off, so scoring the target
    y with the shifted recorded interval gives the scores of attendance."""
    from experiments import metrics as M
    return M.score(pred, y, bins=bins_for(y, off))


def smm_job(seed, inp, arm):
    import experiments.ompfix  # noqa: F401
    from experiments import metrics as M
    from experiments.hsmm_benchmarks import ARMS, fit_arm
    tr, va, te, cat, num, tgt, off = prepare(inp)
    assert not num
    loc, scale, policy = ARMS[arm]
    m, g, _, t_all = fit_arm(cat, tgt, seed, loc, scale, policy, tr, va)
    y = te[tgt].to_numpy(float)
    res = score(M.Predictive(mean=m.predict(te), kind=M.KIND_MIXTURE, smm=m, df=te), y, off)
    return [dict(seed=seed, model=arm, input=inp, gamma=g, n_subsets=len(m.subsets_),
                 fit_seconds=t_all, **res)]


def kernel_job(seed, inp):
    """H-SMM-K and K-SMM-global (kernel cells, paired rule, as in the paper)."""
    import experiments.ompfix  # noqa: F401
    from smm.kernel_smm import KernelSMM
    tr, va, te, cat, num, tgt, off = prepare(inp)
    assert not num
    y = te[tgt].to_numpy(float)
    rows, cache = [], None
    for hier, name in ((True, "H-SMM-K"), (False, "K-SMM-global")):
        m = KernelSMM(cat, tgt, hierarchical=hier, seed=seed).fit(tr, va, cache=cache)
        cache = m.cache_
        m.use("paired")
        res, _ = m.score(te, bins=bins_for(y, off), zero=None)
        rows.append(dict(seed=seed, model=name, input=inp, gamma=m.gamma_,
                         n_subsets=2 ** len(cat) - 1, fit_seconds=m.fit_seconds_, **res))
    return rows


def comparator_job(model, inp):
    """CatBoost, LightGBM or NGBoost on one input, tuned as in experiments/tuned_baselines.py.
    The NBA split is fixed and the learners are seeded, so one run serves every seed.
    CatBoost and LightGBM take missing numbers as they are; NGBoost gets the training median
    and a missing indicator."""
    import experiments.ompfix  # noqa: F401
    import numpy as np
    from experiments import metrics as M
    from experiments.metrics import crps_gaussian
    from experiments.tuned_baselines import GRIDS, _configs, _fit_ngboost
    tr, va, te, cat, num, tgt, off = prepare(inp)
    y_tr, y_va, y = (d[tgt].to_numpy(float) for d in (tr, va, te))
    if model == "CatBoost":
        from catboost import CatBoostRegressor
        X = [d[cat + num] for d in (tr, va, te)]
        def fit(p):
            return CatBoostRegressor(random_seed=42, verbose=0, **p).fit(
                X[0], y_tr, cat_features=list(range(len(cat))))
    else:
        from sklearn.preprocessing import OneHotEncoder
        enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False).fit(tr[cat].astype(str))
        med = tr[num].median()
        def design(d):
            z = d[num].to_numpy(float)
            if model == "NGBoost" and num:
                z = np.hstack([d[num].fillna(med).to_numpy(float),
                               d[num].isna().to_numpy(float)])
            return np.hstack([enc.transform(d[cat].astype(str)), z])
        X = [design(d) for d in (tr, va, te)]
        if model == "LightGBM":
            import lightgbm as lgb
            def fit(p):
                return lgb.LGBMRegressor(random_state=42, verbose=-1, **p).fit(X[0], y_tr)
        else:
            def fit(p):
                return _fit_ngboost(X[0], y_tr, p)

    def dist(m, x):
        if model == "NGBoost":
            d = m.pred_dist(x)
            return np.asarray(d.loc), np.asarray(d.scale)
        sd = float(np.std(y_tr - m.predict(X[0])))
        mu = m.predict(x)
        return mu, np.full(len(mu), sd)

    t0 = time.perf_counter()
    best = (np.inf, None, None)
    for p in _configs(GRIDS[model]):
        m = fit(p)
        v = crps_gaussian(y_va, *dist(m, X[1]))
        if v < best[0]:
            best = (v, m, p)
    m = best[1]
    mu, sd = dist(m, X[2])
    res = score(M.Predictive(mean=mu, std=sd, kind=M.KIND_DISTRIBUTIONAL if model == "NGBoost"
                             else M.KIND_RESIDUAL), y, off)
    return [dict(seed=np.nan, model=model, input=inp, gamma=np.nan, n_subsets=np.nan,
                 fit_seconds=time.perf_counter() - t0, params=str(best[2]), **res)]


def _run(jobs, out, workers):
    import pandas as pd
    out.mkdir(parents=True, exist_ok=True)
    tags = lambda args: "_".join(str(a) for a in args)                 # noqa: E731
    jobs = [(fn, a) for fn, a in jobs if not (out / f"{tags(a)}.csv").exists()]  # resume
    print(len(jobs), "jobs to run", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(fn, *args): (fn.__name__, args) for fn, args in jobs}
        for f in as_completed(futs):
            name, args = futs[f]
            tag = "_".join(str(a) for a in args)
            try:
                rows = f.result()
            except Exception as e:                                   # keep the other jobs
                print("FAILED", tag, repr(e), flush=True)
                continue
            pd.DataFrame(rows).to_csv(out / f"{tag}.csv", index=False)
            for r in rows:
                print(f"{r['model']:>10} {r['input']:>11}  CRPS={r['CRPS']:7.1f}  "
                      f"LS={r['LS']:.3f}  RMSE={r['RMSE']:7.1f}  Cov95={r['Cov95']:.3f}  "
                      f"subsets={r['n_subsets']}  {r['fit_seconds']:.0f}s", flush=True)


def pilot(workers):
    jobs = ([(kernel_job, (42, "small-b8"))]
            + [(smm_job, (42, inp, "H-SMM")) for inp in ("cat", "small-b8", "full-b4")]
            + [(smm_job, (42, "small-b8", "SMM-global"))]
            + [(comparator_job, (m, inp)) for m in ("CatBoost", "LightGBM", "NGBoost")
               for inp in ("cat", "small-raw", "full-raw", "small-b8")])
    _run(jobs, OUT / "pilot", workers)


SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]          # as experiments/hsmm_benchmarks.py
SMALL_BINNED = [f"small-b{B}" for B in BINS]


def run(workers):
    """The ten seeds for the two-predictor inputs; the comparators once (seed-independent).
    Longest jobs first. Kernel cells on the categories alone are the paper's runs
    (manifest hsmm_benchmarks, method KH-SMM), read by merge()."""
    jobs = ([(kernel_job, (s, inp)) for inp in SMALL_BINNED for s in SEEDS]
            + [(comparator_job, (m, inp)) for m in ("LightGBM", "NGBoost", "CatBoost")
               for inp in ["cat", "small-raw", "full-raw"] + SMALL_BINNED]
            + [(smm_job, (s, inp, arm)) for inp in SMALL_BINNED for s in SEEDS
               for arm in ("H-SMM", "SMM-global")]
            + [(smm_job, (s, "cat", "H-SMM")) for s in SEEDS]
            + offset_jobs())
    _run(jobs, OUT / "runs", workers)


def offset_jobs():
    """The six categories predicting attendance minus recent attendance."""
    return ([(comparator_job, (m, "offset-cat")) for m in ("LightGBM", "NGBoost", "CatBoost")]
            + [(kernel_job, (s, "offset-cat")) for s in SEEDS]
            + [(smm_job, (s, "offset-cat", arm)) for s in SEEDS
               for arm in ("H-SMM", "SMM-global")])


def offset(workers):
    _run(offset_jobs(), OUT / "runs", workers)


def five(workers):
    """All five predictors in four bins: H-SMM for seed 42 only (2,047 subsets, about 70 min
    for its three values of gamma) and the comparators on the same bins."""
    _run([(smm_job, (42, "full-b4", "H-SMM"))]
         + [(comparator_job, (m, "full-b4")) for m in ("LightGBM", "NGBoost", "CatBoost")],
         OUT / "runs", workers)


PAPER_METHODS = {"KH-SMM": "H-SMM-K", "K-SMM-global": "K-SMM-global", "H-SMM": "H-SMM",
                 "SMM-global": "SMM-global", "NGBoost": "NGBoost", "LightGBM": "LightGBM",
                 "CatBoost": "CatBoost"}


def merge(_=None):
    """Per-job CSVs -> manifest table nba_continuous. The categories-only rows are the
    paper's runs (manifest hsmm_benchmarks), so that they match its main table; this
    script's own categories-only runs are kept as input "cat-rerun", a check (NGBoost fits
    are not exactly reproducible: its base trees are not seeded)."""
    import pandas as pd
    from experiments import manifest as Man
    d = pd.concat([pd.read_csv(f) for f in sorted((OUT / "runs").glob("*.csv"))],
                  ignore_index=True)
    d.loc[d.input == "cat", "input"] = "cat-rerun"
    b = Man.read_table("hsmm_benchmarks")
    b = b[(b.dataset == "nba") & b.method.isin(list(PAPER_METHODS))].copy()
    b = b.assign(model=b.method.map(PAPER_METHODS), input="cat")
    d = pd.concat([d, b[[c for c in d.columns if c in b.columns]]], ignore_index=True)
    Man.write_table(d, "nba_continuous")
    g = d.groupby(["input", "model"])[["CRPS", "LS", "RMSE", "Cov95"]].mean()
    print(g.sort_values(["input", "CRPS"]).round(3).to_string())
    print("merged", len(d), "rows")


# ---- paper tables and macros ----------------------------------------------------------
MIXTURES = ["H-SMM-K", "K-SMM-global", "H-SMM", "SMM-global"]
COMPARATORS = ["NGBoost", "LightGBM", "CatBoost"]
MAIN_BLOCKS = [
    ("cat", "Categories only", MIXTURES + COMPARATORS),
    ("offset-cat", "Deviation from recent attendance", MIXTURES + COMPARATORS),
    ("small-raw", "Recent attendance and peak, continuous", COMPARATORS),
    ("full-b4", "Five predictors, four bins", ["H-SMM"] + COMPARATORS),
    ("full-raw", "Five predictors, continuous", COMPARATORS),
]
MACRO_INPUT = {"cat": "Cat", "offset-cat": "Off", "small-b4": "BinFour", "small-b8": "BinEight",
               "small-b16": "BinSixteen", "small-raw": "Raw", "full-b4": "FiveBin",
               "full-raw": "FiveRaw"}
MACRO_MODEL = {"H-SMM-K": "K", "K-SMM-global": "Kg", "H-SMM": "H", "SMM-global": "G",
               "NGBoost": "Ng", "LightGBM": "Lg", "CatBoost": "Cb"}
FMT = {"CRPS": "{:.0f}", "LS": "{:.3f}", "RMSE": "{:.0f}", "Cov95": "{:.3f}"}
HEAD = "% Generated by experiments/hsmm_nba_continuous.py -- do not edit by hand.\n"


def _cell(v, col, best):
    s = FMT[col].format(v)
    return f"\\textbf{{{s}}}" if best is not None and FMT[col].format(best) == s else s


def _main_table(M):
    lines = []
    for inp, title, models in MAIN_BLOCKS:
        rows = [(m, M.loc[(m, inp)]) for m in models if (m, inp) in M.index]
        best = {c: min(r[c] for _, r in rows) for c in ("CRPS", "LS", "RMSE")}
        if lines:
            lines.append("\\addlinespace")
        lines.append(f"\\multicolumn{{5}}{{l}}{{\\textit{{{title}}}}} \\\\")
        for m, r in rows:
            star = "$^{*}$" if inp == "full-b4" and m == "H-SMM" else ""
            lines.append(f"\\quad {m}{star} & " + " & ".join(
                _cell(r[c], c, best.get(c)) for c in ("CRPS", "LS", "RMSE", "Cov95")) + " \\\\")
    return (HEAD + "\\begin{tabular}{lrrrr}\n\\toprule\nModel & CRPS & LS & RMSE & Cov95 \\\\\n"
            "\\midrule\n" + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def _bins_table(M):
    cols = [(c, f"small-b{B}") for c in ("CRPS", "LS", "RMSE") for B in BINS]
    best = {k: min(M.loc[(m, k[1]), k[0]] for m in MIXTURES + COMPARATORS) for k in cols}
    lines = []
    for m in MIXTURES + COMPARATORS:
        if m == COMPARATORS[0]:
            lines.append("\\midrule")
        lines.append(f"{m} & " + " & ".join(
            _cell(M.loc[(m, i), c], c, best[(c, i)]) for c, i in cols) + " \\\\")
    nb = " & ".join(str(B) for B in BINS)
    return (HEAD + "\\begin{tabular}{l" + "r" * len(cols) + "}\n\\toprule\n"
            "& \\multicolumn{3}{c}{CRPS} & \\multicolumn{3}{c}{LS} & \\multicolumn{3}{c}{RMSE} \\\\\n"
            "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}\n"
            f"Model ($B$ bins) & {nb} & {nb} & {nb} \\\\\n\\midrule\n"
            + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular}\n")


def tables(_=None):
    """manifest nba_continuous -> paper/tables/hsmm_nba_continuous.tex (main comparison),
    paper/tables/hsmm_nba_bins.tex (number of bins) and paper/generated/hsmm_nba_continuous.tex
    (macros \\Nc...). Every comparative statement of Online Resource 1, Section S3.2 is
    asserted here, so a rerun that changes one fails instead of leaving the text wrong."""
    import numpy as np
    from experiments import manifest as Man, nba_continuous_features as F
    d = Man.read_table("nba_continuous")
    M = d.groupby(["model", "input"])[["CRPS", "LS", "RMSE", "Cov95", "fit_seconds"]].mean()
    main, bins = _main_table(M), _bins_table(M)
    (ROOT / "paper" / "tables" / "hsmm_nba_continuous.tex").write_text(main)
    (ROOT / "paper" / "tables" / "hsmm_nba_bins.tex").write_text(bins)

    mac = {}
    for (model, inp), r in M.iterrows():
        if model in MACRO_MODEL and inp in MACRO_INPUT:
            k = f"Nc{MACRO_MODEL[model]}{MACRO_INPUT[inp]}"
            mac.update({f"{k}Crps": FMT["CRPS"].format(r.CRPS), f"{k}Ls": FMT["LS"].format(r.LS),
                        f"{k}Rmse": FMT["RMSE"].format(r.RMSE), f"{k}Cov": FMT["Cov95"].format(r.Cov95)})
    get = lambda m, i, c="CRPS": M.loc[(m, i), c]                           # noqa: E731
    pct = lambda a, b: f"{100 * (1 - a / b):.1f}"                           # noqa: E731
    binned = [f"small-b{B}" for B in BINS]
    two = ["offset-cat", "small-raw"] + binned          # at most recent attendance and peak
    rows2 = [(m, i) for (m, i) in M.index if i in two and m in MACRO_MODEL]
    k_off = ("H-SMM-K", "offset-cat")

    # claims of the text, checked
    assert min(rows2, key=lambda k: M.loc[k, "CRPS"]) == k_off
    assert min(rows2, key=lambda k: M.loc[k, "RMSE"]) == k_off
    lower = {k for k in M.index if k[1] in MACRO_INPUT and k[0] in MACRO_MODEL
             and M.loc[k, "CRPS"] < M.loc[k_off, "CRPS"]}
    assert lower == {("NGBoost", "full-raw")}, lower
    for i in binned:                                    # H-SMM(-K): lower LS than comparators
        assert max(get(m, i, "LS") for m in ("H-SMM", "H-SMM-K")) < \
            min(get(m, i, "LS") for m in COMPARATORS)
        assert get("H-SMM-K", i, "RMSE") > min(get(m, i, "RMSE") for m in COMPARATORS)
    table = [k for k in M.index if k[1] in MACRO_INPUT and k[0] in MACRO_MODEL]
    assert sorted(table, key=lambda k: M.loc[k, "LS"])[:2] == [("H-SMM", "full-b4"),
                                                               ("H-SMM", "small-b16")]
    for i in binned:                                    # Student-t: bins beat the offset in LS
        assert get("H-SMM", i, "LS") < get("H-SMM", "offset-cat", "LS")
        assert get("H-SMM", i, "RMSE") > get("H-SMM", "offset-cat", "RMSE")
    assert all(M.loc[(m, i), "CRPS"] < M.loc[(m, "cat"), "CRPS"]
               for m in MACRO_MODEL for i in binned + ["offset-cat"])
    assert get("H-SMM-K", "offset-cat", "LS") < min(
        get(m, i, "LS") for m in COMPARATORS for i in two + ["full-b4"])

    best_bin = {B: min(MIXTURES + COMPARATORS, key=lambda m: get(m, f"small-b{B}"))
                for B in BINS}
    comp_rmse = [min(get(m, i, "RMSE") for m in COMPARATORS) for i in binned]
    k_rmse = [get("H-SMM-K", i, "RMSE") for i in binned]
    mix_cov = M.loc[[k for k in M.index if k[0] in MIXTURES and k[1] in MACRO_INPUT], "Cov95"]
    ng = d[(d.model == "NGBoost") & d.input.isin(["cat", "cat-rerun"])].CRPS
    sd = d[d.model.isin(MIXTURES) & d.input.isin(["offset-cat"])].groupby("model").CRPS.std()
    best_off = min(COMPARATORS, key=lambda m: get(m, "offset-cat"))
    best_raw = min(COMPARATORS, key=lambda m: get(m, "small-raw"))
    tr_, va_, te_ = F.load_splits()
    y = te_[TGT].to_numpy(float)
    o = te_.recent_att.fillna(tr_[TGT].mean()).to_numpy(float)
    word = {4: "Four", 8: "Eight", 16: "Sixteen"}
    mac.update({f"NcBestBin{word[B]}": best_bin[B] for B in BINS})
    mac.update(
        NcBestCompOff=best_off, NcBestCompOffCrps=FMT["CRPS"].format(get(best_off, "offset-cat")),
        NcBestCompRaw=best_raw, NcBestCompRawCrps=FMT["CRPS"].format(get(best_raw, "small-raw")),
        NcHierGainK=pct(get("H-SMM-K", "offset-cat"), get("K-SMM-global", "offset-cat")),
        NcHierGainH=pct(get("H-SMM", "offset-cat"), get("SMM-global", "offset-cat")),
        NcHierGainKCat=pct(get("H-SMM-K", "cat"), get("K-SMM-global", "cat")),
        NcHierGainHCat=pct(get("H-SMM", "cat"), get("SMM-global", "cat")),
        NcHierGainKBin=pct(get("H-SMM-K", "small-b8"), get("K-SMM-global", "small-b8")),
        NcHierGainHBin=pct(get("H-SMM", "small-b8"), get("SMM-global", "small-b8")),
        NcKOffGain=f"{100 * (1 - get('H-SMM-K', 'offset-cat') / get('H-SMM-K', 'cat')):.0f}",
        NcKBinRmseMin=f"{min(k_rmse):.0f}", NcKBinRmseMax=f"{max(k_rmse):.0f}",
        NcCompBinRmseMin=f"{min(comp_rmse):.0f}", NcCompBinRmseMax=f"{max(comp_rmse):.0f}",
        NcMixCovMin=f"{mix_cov.min():.3f}", NcMixCovMax=f"{mix_cov.max():.3f}",
        NcNgSpread=f"{100 * (ng.max() - ng.min()) / ng.mean():.1f}",
        NcSdMax=f"{sd.max():.1f}",
        NcKOffFit=f"{get('H-SMM-K', 'offset-cat', 'fit_seconds'):.0f}",
        NcHFiveBinMin=f"{get('H-SMM', 'full-b4', 'fit_seconds') / 60:.0f}",
        NcHBinFit=f"{get('H-SMM', 'small-b8', 'fit_seconds'):.0f}",
        NcMissTr=str(int(tr_.recent_att.isna().sum())), NcMissVa=str(int(va_.recent_att.isna().sum())),
        NcMissTe=str(int(te_.recent_att.isna().sum())),
        NcKRecent=str(F.K_RECENT), NcKDow=str(F.K_DOW),
        NcOffsetRmse=f"{np.sqrt(np.mean((y - o) ** 2)):.0f}")
    with open(ROOT / "paper" / "generated" / "hsmm_nba_continuous.tex", "w") as f:
        f.write(HEAD)
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    print(main)
    print(bins)
    for k, v in mac.items():
        print(f"  {k} = {v}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "pilot"
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    {"pilot": pilot, "run": run, "offset": offset, "five": five, "merge": merge,
     "tables": tables}[cmd](w)
