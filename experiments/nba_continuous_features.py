"""
Continuous predictors for NBA Attendance, known before each game.

  recent_att  mean attendance of the home team's previous K_RECENT home games at the same
              arena (fewer if fewer exist; missing if none)
  recent_min  smallest and largest attendance among the same games
  recent_max
  recent_dow  mean attendance of the home team's previous K_DOW home games at the same arena
              on the same day of the week
  peak_att    highest attendance recorded at the arena before the game (missing if none):
              the largest crowd the arena is known to hold, an observable stand-in for its
              capacity that follows changes such as Boston's sellout figure in November 2019

All use only games played on earlier dates, from all splits in date order, because the
attendance of a past game is known when a later game is forecast. The `capacity` column of
data/nba is not used: it is the largest attendance at the arena over all seasons, test
seasons included.

The rows are those of experiments/datasets.py load_splits("nba"), in the same order.
"""

import pathlib

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "nba"
K_RECENT = 10
K_DOW = 5
CONT = ["recent_att", "recent_min", "recent_max", "recent_dow", "peak_att"]
SMALL = ["recent_att", "peak_att"]


def _all_games():
    parts = []
    for split in ("train", "val", "test"):
        d = pd.read_csv(DATA / f"{split}.csv")
        parts.append(d.assign(split=split, row=np.arange(len(d))))
    g = pd.concat(parts, ignore_index=True)
    g["date"] = pd.to_datetime(g["date_game"])
    return g


def _prior_features(g):
    """The continuous predictors of every game, from strictly earlier dates."""
    known = g[g["attendance"].notna()].sort_values(["date", "game_id"])
    out = {c: pd.Series(np.nan, index=g.index) for c in CONT}
    for _, team_games in g.groupby(["home_team_name", "arena_name"]):
        past = known.loc[known.index.isin(team_games.index)]
        dates, att = past["date"].to_numpy(), past["attendance"].to_numpy(float)
        dows = past["day_of_week"].to_numpy()
        for i, day, dow in zip(team_games.index, team_games["date"].to_numpy(),
                               team_games["day_of_week"].to_numpy()):
            k = np.searchsorted(dates, day, side="left")          # games before this date
            if k:
                w = att[max(0, k - K_RECENT):k]
                out["recent_att"][i], out["recent_min"][i], out["recent_max"][i] = w.mean(), w.min(), w.max()
                same = att[:k][dows[:k] == dow][-K_DOW:]
                if len(same):
                    out["recent_dow"][i] = same.mean()
    for _, arena_games in g.groupby("arena_name"):
        past = known.loc[known.index.isin(arena_games.index)]
        dates = past["date"].to_numpy()
        runmax = np.maximum.accumulate(past["attendance"].to_numpy(float))
        for i, day in zip(arena_games.index, arena_games["date"].to_numpy()):
            k = np.searchsorted(dates, day, side="left")
            if k:
                out["peak_att"][i] = runmax[k - 1]
    return g.assign(**out)


def load_splits(bins=None):
    """train/val/test as datasets.load_splits("nba"), plus the continuous predictors and,
    for each B in `bins`, their codes in B quantile bins of the training split (a missing
    value gets a code of its own)."""
    from experiments import datasets as D
    cfg = D.DATASETS["nba"]
    keep = cfg["cat_cols"] + [cfg["target"]]
    g = _prior_features(_all_games())
    out = []
    for split in ("train", "val", "test"):
        d = g[g["split"] == split].sort_values("row")
        d = d.dropna(subset=keep).reset_index(drop=True)          # as datasets.load_splits
        out.append(d[keep + CONT + ["date", "game_id"]].copy())
    tr, va, te = D._encode(*out, cfg["cat_cols"])
    for B in bins or ():
        for c in CONT:
            edges = np.unique(np.nanquantile(tr[c], np.linspace(0, 1, B + 1)))
            edges[0], edges[-1] = -np.inf, np.inf
            for d in (tr, va, te):
                code = pd.cut(d[c], bins=edges, labels=False, include_lowest=True)
                d[f"{c}_b{B}"] = code.fillna(len(edges) - 1).astype(int)
    return tr, va, te
