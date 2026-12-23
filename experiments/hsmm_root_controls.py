"""
How much of the hierarchy's gain with kernel cells comes from the parents, and how much
from borrowing less from the root? Controls on the benchmark datasets, the counterpart of
experiments/sgemm_controls.py for the main experiments.

For every dataset and seed of the main benchmark (same splits, same recorded-outcome
scores) the forecasts compared are

  H-SMM-K        the fitted hierarchy, as in the paper (paired selection rule)
  equal-root     the same fit, with every cell keeping its own kernel density and the root
                 share it has in the hierarchy (same mixture weights and bandwidth): the root
                 gets the same weight at every input, so the difference from H-SMM-K is what
                 sending probability to the intermediate parents adds
  frozen-root    the same fit, with every cell borrowing directly from the root (the
                 borrowing fractions of the hierarchy, all sent to the root)
  SMM-K          root pooling refitted, as in the paper
  SMM-K-tuned    root pooling refitted with every cell's borrowing strength multiplied by
                 m in MULTS, selected on validation data with the bandwidth and gamma
  H-SMM-K-tuned  the hierarchy refitted with the same multipliers

The H-SMM-K and SMM-K forecasts must reproduce the paper's (manifest hsmm_benchmarks,
methods KH-SMM and K-SMM-global); merge() checks this. Per-row scores are kept so that
the comparison can be split by the training count of the test input's full combination
and by unseen levels. Diamonds is omitted: there the hierarchy leaves the CRPS unchanged
(Table tab:kcells) and a tuned fit takes over half an hour.

Usage
  python experiments/hsmm_root_controls.py run [--workers 6]
  python experiments/hsmm_root_controls.py merge
  python experiments/hsmm_root_controls.py tables   # supplement S11 tables and macros
"""
import sys
import time
import pathlib
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "tables" / "hsmm_root_controls"
DATASETS = ["nba", "ames_housing", "bike_sharing", "student_performance", "forest_fires"]
SEEDS = [42, 7, 13, 99, 2024, 11, 17, 23, 31, 47]          # as experiments/hsmm_benchmarks.py
MULTS = (0.05, 0.2, 1.0, 4.0)
KINDS = ("hier", "root", "root_tuned", "hier_tuned")
PAPER = {"H-SMM-K": "KH-SMM", "SMM-K": "K-SMM-global"}


def strata(tr, te, cat):
    """Training count of each test row's full combination, and whether a level is unseen."""
    import numpy as np
    n = tr.groupby(cat).size().rename("n_full").reset_index()
    n_full = te[cat].merge(n, on=cat, how="left")["n_full"].fillna(0).to_numpy(int)
    unseen = np.zeros(len(te), bool)
    for c in cat:
        unseen |= ~te[c].isin(set(tr[c])).to_numpy()
    return n_full, unseen


def job(name, seed, kind):
    import experiments.ompfix  # noqa: F401
    import numpy as np
    import pandas as pd
    import torch
    from experiments import datasets as D
    from smm.scalable import KernelHSMM
    torch.set_num_threads(1)
    cfg = D.DATASETS[name]
    cat, tgt = cfg["cat_cols"], cfg["target"]
    tr, va, te = D.splits_for_seed(name, seed)
    y = te[tgt].to_numpy(float)
    bins, zero = D.recorded_interval(name, y), D.recorded_zero(name, y)
    hier = kind in ("hier", "hier_tuned")
    kw = dict(kappa_mults=MULTS) if kind.endswith("tuned") else {}
    t0 = time.perf_counter()
    m = KernelHSMM(cat, tgt, hierarchical=hier, seed=seed, threads=1, **kw).fit(tr, va)
    m.use("paired")
    fit_s = time.perf_counter() - t0
    scored = []
    if kind == "hier":
        scored.append(("H-SMM-K",) + m.score(te, bins=bins, zero=zero))
        scored.append(("equal-root",) + m.score(te, bins=bins, zero=zero, variant="root_matched"))
        m.hierarchical = False
        scored.append(("frozen-root",) + m.score(te, bins=bins, zero=zero))
        m.hierarchical = True
    else:
        label = {"root": "SMM-K", "root_tuned": "SMM-K-tuned", "hier_tuned": "H-SMM-K-tuned"}
        scored.append((label[kind],) + m.score(te, bins=bins, zero=zero))
    n_full, unseen = strata(tr, te, cat)
    rows, per = [], []
    for method, met, r in scored:
        rows.append(dict(dataset=name, seed=seed, method=method, h_mult=m.h_mult_,
                         gamma=m.gamma_, kmult=m.kmult_, fit_seconds=fit_s,
                         **{k: v for k, v in met.items() if k != "kind"}))
        per.append(pd.DataFrame(dict(dataset=name, seed=seed, method=method,
                                     row=np.arange(len(y)), crps=r["crps"], ls=r.get("ls"),
                                     root=r["root"], n_full=n_full, unseen=unseen)))
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"{name}_s{seed}_{kind}"
    pd.DataFrame(rows).to_csv(OUT / f"{tag}.csv", index=False)
    pd.concat(per, ignore_index=True).to_parquet(OUT / f"{tag}_rows.parquet", index=False)
    return tag, {r["method"]: round(r["CRPS"], 4) for r in rows}, round(fit_s)


def run(workers):
    todo = [(d, s, k) for k in ("hier_tuned", "root_tuned", "hier", "root") for d in DATASETS
            for s in SEEDS if not (OUT / f"{d}_s{s}_{k}.csv").exists()]
    todo.sort(key=lambda t: (t[0] != "nba", not t[2].endswith("tuned")))    # longest first
    print(len(todo), "jobs to run", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(job, *t): t for t in todo}
        for f in as_completed(futs):
            try:
                print(*f.result(), flush=True)
            except Exception as e:                                   # keep the other jobs
                print("FAILED", futs[f], repr(e), flush=True)


def merge():
    """Per-job files -> manifest tables hsmm_root_controls and hsmm_root_controls_rows,
    after checking H-SMM-K and SMM-K against the paper's runs."""
    import numpy as np
    import pandas as pd
    from experiments import manifest as Man
    d = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob("*.csv"))], ignore_index=True)
    rows = pd.concat([pd.read_parquet(p) for p in sorted(OUT.glob("*_rows.parquet"))],
                     ignore_index=True)
    paper = Man.read_table("hsmm_benchmarks").set_index(["dataset", "method", "seed"])
    worst = 0.0
    for ours, theirs in PAPER.items():
        for _, r in d[d.method == ours].iterrows():
            p = paper.loc[(r.dataset, theirs, r.seed)]
            for c in ("CRPS", "LS"):
                worst = max(worst, abs(r[c] - p[c]) / max(1.0, abs(p[c])))
    print(f"largest relative difference from the paper's H-SMM-K / SMM-K: {worst:.2e}")
    assert worst < 1e-6, "the controls are not scored against the paper's fits"
    Man.write_table(d, "hsmm_root_controls")
    Man.write_table(rows, "hsmm_root_controls_rows")
    g = d.groupby(["dataset", "method"])[["CRPS", "LS", "RMSE", "Cov95"]].mean()
    print(g.round(4).to_string())
    print("merged", len(d), "rows;", len(rows), "per-row scores")


NAMES = {"nba": "NBA", "ames_housing": "Ames", "bike_sharing": "Bike",
         "student_performance": "Student", "forest_fires": "Forest"}
CONTROLS = [("equal-root", "Eq", "Equal root mass"), ("frozen-root", "Fr", "Frozen root"),
            ("SMM-K", "G", "SMM-K (root pooling)"),
            ("SMM-K-tuned", "Gt", "SMM-K, borrowing selected"),
            ("H-SMM-K-tuned", "Ht", "H-SMM-K, borrowing selected")]
STRATA = [("new", "0, new level", "New"), ("absent", "0, known values", "Absent"),
          ("one", "1--2", "Few"), ("mid", "3--19", "Mid"), ("many", "$\\ge$20", "Many")]
STRATA_DATASETS = ["nba", "ames_housing"]
MIN_ROWS = 20
HEAD = "% auto-generated by experiments/hsmm_root_controls.py -- do not edit\n"


def signed(v, d=1):
    return ("$-$" if v < 0 else "$+$") + f"{abs(v):.{d}f}"


def stratum(n_full, unseen):
    import numpy as np
    return np.select([(n_full == 0) & unseen, n_full == 0, n_full <= 2, n_full <= 19],
                     ["new", "absent", "one", "mid"], "many")


def compare(rows, a, c):
    """Relative difference (%) of the summed CRPS of forecast a from forecast c, the number
    of seeds in which a has the lower mean CRPS, the number of seeds in which the two
    forecasts are identical, and the mean per-observation difference in LS."""
    import numpy as np
    A, C = rows[rows.method == a].set_index(["seed", "row"]), rows[rows.method == c].set_index(["seed", "row"])
    C = C.reindex(A.index)
    dc = 100 * (A.crps.sum() / C.crps.sum() - 1)
    pa, pc = A.crps.groupby("seed").mean(), C.crps.groupby("seed").mean()
    same = (A.crps - C.crps).abs().groupby("seed").max() < 1e-9 * max(1.0, float(C.crps.abs().mean()))
    wins = int(((pa < pc) & ~same).sum())
    dl = float((A.ls - C.ls).mean()) if A.ls.notna().all() else np.nan
    return dc, wins, int(same.sum()), pa.size, dl


def cell(dc, wins, ties, n):
    if ties == n:
        return "identical"
    return f"{signed(dc)} ({wins}/{n})" + (f"$^\\ast$" if ties else "")


def tables():
    """Supplement tables (overall and by support of the full combination) and macros for
    paper/hsmm_paper.tex, with checks of the statements the paper makes from them."""
    import numpy as np
    import pandas as pd
    from experiments import manifest as Man
    d = Man.read_table("hsmm_root_controls")
    R = Man.read_table("hsmm_root_controls_rows")
    R["stratum"] = stratum(R.n_full.to_numpy(), R.unseen.to_numpy())
    mac, res = {}, {}
    # overall table: rows = forecasts, columns = datasets
    crps_row, ls_row = ["H-SMM-K"], ["H-SMM-K"]
    dc_rows = {k: [lab] for _, k, lab in CONTROLS}
    dl_rows = {k: [lab] for _, k, lab in CONTROLS}
    any_tie = False
    for ds in DATASETS:
        nm = NAMES[ds]
        g = R[R.dataset == ds]
        h = d[(d.dataset == ds) & (d.method == "H-SMM-K")]
        crps_row.append(f"{h.CRPS.mean():.4g}")
        ls_row.append(f"{h.LS.mean():.3f}")
        mac[f"Rc{nm}Crps"] = f"{h.CRPS.mean():.4g}"
        mac[f"Rc{nm}Ls"] = f"{h.LS.mean():.3f}"
        for meth, k, _ in CONTROLS:
            dc, wins, ties, n, dl = compare(g, "H-SMM-K", meth)
            any_tie |= 0 < ties < n
            res[(ds, k)] = (dc, wins, ties, n, dl)
            dc_rows[k].append(cell(dc, wins, ties, n))
            dl_rows[k].append("identical" if ties == n else signed(dl, 3))
            mac[f"Rc{nm}{k}Crps"] = signed(dc)
            mac[f"Rc{nm}{k}CrpsAbs"] = f"{abs(dc):.1f}"
            mac[f"Rc{nm}{k}Wins"] = f"{wins}/{n}"
            mac[f"Rc{nm}{k}Ls"] = signed(dl, 3)
            mac[f"Rc{nm}{k}LsAbs"] = f"{abs(dl):.3f}"
            mac[f"Rc{nm}{k}CrpsCtrl"] = f"{d[(d.dataset == ds) & (d.method == meth)].CRPS.mean():.4g}"
        for meth, k in (("SMM-K-tuned", "Gt"), ("H-SMM-K-tuned", "Ht")):
            sel = d[(d.dataset == ds) & (d.method == meth)].kmult
            mac[f"Rc{nm}{k}Mult"] = ", ".join(f"{m:g}" for m in sorted(sel.unique()))
            mac[f"Rc{nm}{k}MultOne"] = f"{int((sel == 1.0).sum())}/{sel.size}"
    cols = "l" + "r" * len(DATASETS)
    head = " & " + " & ".join(NAMES[ds] for ds in DATASETS) + " \\\\\n\\midrule\n"
    span = f"\\multicolumn{{{len(DATASETS) + 1}}}{{l}}"
    body = (" & ".join(crps_row) + " \\\\\n" + span + "{$\\Delta$CRPS (\\%) of H-SMM-K from} \\\\\n"
            + "".join("\\quad " + " & ".join(dc_rows[k]) + " \\\\\n" for _, k, _ in CONTROLS)
            + "\\addlinespace\n" + " & ".join(ls_row).replace("H-SMM-K", "H-SMM-K, LS") + " \\\\\n"
            + span + "{$\\Delta$LS of H-SMM-K from} \\\\\n"
            + "".join("\\quad " + " & ".join(dl_rows[k]) + " \\\\\n" for _, k, _ in CONTROLS))
    body = body.replace("H-SMM-K & ", "H-SMM-K, CRPS & ", 1)
    tex = HEAD + f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n" + head + body + "\\bottomrule\n\\end{tabular}\n"
    (ROOT / "paper" / "tables" / "hsmm_root_controls.tex").write_text(tex)
    print(tex)
    # by support of the full combination, NBA and Ames
    lines = []
    for ds in STRATA_DATASETS:
        nm, g, first = NAMES[ds], R[R.dataset == ds], True
        h = g[g.method == "H-SMM-K"]
        for key, lab, mkey in STRATA:
            b = g[g.stratum == key]
            share = 100 * (h.stratum == key).mean()
            if (h.stratum == key).sum() < MIN_ROWS:
                continue
            cells = [f"{share:.0f}" if share >= 1 else f"{share:.1f}"]
            for meth, k in (("equal-root", "Eq"), ("frozen-root", "Fr"), ("SMM-K-tuned", "Gt")):
                dc, wins, ties, n, _ = compare(b, "H-SMM-K", meth)
                cells.append(cell(dc, wins, ties, n))
                res[(ds, key, k)] = (dc, wins, ties, n)
                mac[f"Rc{nm}{mkey}{k}Crps"] = signed(dc)
                mac[f"Rc{nm}{mkey}{k}Wins"] = f"{wins}/{n}"
            mac[f"Rc{nm}{mkey}Share"] = cells[0]
            lines.append(f"{nm if first else ''} & {lab} & " + " & ".join(cells) + " \\\\")
            first = False
        lines.append("\\addlinespace")
        if ds != "nba":                                  # on Ames there is no gain to divide
            continue
        # where the gain over tuned root pooling comes from
        H = g[g.method == "H-SMM-K"].set_index(["seed", "row"])
        T = g[g.method == "SMM-K-tuned"].set_index(["seed", "row"]).reindex(H.index)
        gain = T.crps - H.crps
        mac[f"Rc{nm}AbsentGainShare"] = f"{100 * gain[H.stratum == 'absent'].sum() / gain.sum():.0f}"
    tex2 = (HEAD + "\\begin{tabular}{llrrrr}\n\\toprule\n"
            " & Training count of & Test & \\multicolumn{3}{c}{$\\Delta$CRPS (\\%) of H-SMM-K from} \\\\\n"
            "\\cmidrule(lr){4-6}\n"
            "Dataset & full combination & rows (\\%) & Equal root mass & Frozen root & "
            "SMM-K, borrowing selected \\\\\n\\midrule\n" + "\n".join(lines[:-1])
            + "\n\\bottomrule\n\\end{tabular}\n")
    (ROOT / "paper" / "tables" / "hsmm_root_controls_support.tex").write_text(tex2)
    print(tex2)
    mac["RcAnyTie"] = "yes" if any_tie else "no"
    with open(ROOT / "paper" / "generated" / "hsmm_root_controls.tex", "w") as f:
        f.write("% Generated by experiments/hsmm_root_controls.py -- do not edit by hand.\n")
        for k, v in mac.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    for k, v in mac.items():
        print(f"  {k} = {v}")
    # the statements of the paper (Sec. sec:support and the supplement)
    for k in ("Eq", "Fr", "G", "Gt"):                    # NBA: the parents matter, every seed
        dc, wins, _, n, _ = res[("nba", k)]
        assert dc < -2 and wins == n, ("nba", k, dc, wins)
    for k in ("Eq", "Gt"):                              # Ames: a tuned or equal-root control matches it
        assert abs(res[("ames_housing", k)][0]) < 0.5, ("ames", k, res[("ames_housing", k)])
    for k in ("Fr", "G"):                               # ... but default root pooling does not
        dc, wins, _, n, _ = res[("ames_housing", k)]
        assert dc < -2 and wins == n, ("ames", k, dc, wins)
    assert res[("nba", "Gt")][4] > 0                   # ... though tuned SMM-K keeps the better LS
    assert set(d[(d.dataset == "nba") & (d.method == "H-SMM-K-tuned")].kmult) == {1.0}
    assert set(d[(d.dataset == "ames_housing") & (d.method == "SMM-K-tuned")].kmult) == {min(MULTS)}
    for ds in ("bike_sharing", "student_performance", "forest_fires"):   # "within about 1%"
        for k in ("Eq", "Fr", "G", "Gt", "Ht"):
            assert abs(res[(ds, k)][0]) < 1.05, (ds, k, res[(ds, k)])
    for key in ("absent", "one", "mid", "many"):        # Ames strata, supplement S11
        assert abs(res[("ames_housing", key, "Gt")][0]) < 1.05, ("ames", key)
        if key != "one":
            assert abs(res[("ames_housing", key, "Eq")][0]) < 1.05, ("ames", key)
        assert res[("ames_housing", "one", "Fr")][0] <= res[("ames_housing", key, "Fr")][0]
    assert abs(res[("nba", "one", "Gt")][0]) < 0.5 and res[("nba", "absent", "Gt")][0] < -2
    nba_absent = [res[("nba", "absent", k)][0] for k in ("Eq", "Gt")]
    for key in ("new", "one", "mid", "many"):           # NBA: the gain sits in absent combinations
        for i, k in enumerate(("Eq", "Gt")):
            if ("nba", key, k) in res:
                assert res[("nba", key, k)][0] > nba_absent[i], ("nba", key, k)
    print("all statements checked")


if __name__ == "__main__":
    cmd = sys.argv[1]
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 6
    {"run": lambda: run(w), "merge": merge, "tables": tables}[cmd]()
