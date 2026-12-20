"""
Download NBA game attendance from the NBA's statistics API and build the splits of the
NBA Attendance benchmark.

    python experiments/download_nba.py                     # all seasons -> data/nba/
    python experiments/download_nba.py --out data/nba_api  # somewhere else

One request per season returns the schedule (date, Eastern tip-off time, teams, and the
arena under its name at the time); one request per game returns its attendance. That is
about 12,400 games, or two to three hours at the default pace. Responses are kept in
<out>/raw/, so an interrupted run continues where it stopped.

Data: NBA.com. The NBA's terms of use (https://www.nba.com/termsofuse) restrict its
statistics to news reporting and private, non-commercial use, with attribution, so this
repository distributes the script and not the data.

The API reports 0 for some games whose attendance it lacks. Only the Toronto Raptors played
without spectators (NO_CROWD); any other 0 is left blank, and the benchmark drops the game.

Splits (as in the paper): games played from October to April, seasons named by their
final year, 2021 left out (restricted attendance); train 2015-2020 and 2022, validation
2023, test 2024 and 2025 up to LAST_DATE, the day on which the paper's data end.
"""

import argparse
import csv
import json
import pathlib
import time

import pandas as pd
import requests

ROOT = pathlib.Path(__file__).resolve().parent.parent
API = "https://stats.nba.com/stats/"
# The API does not answer requests without a browser's headers: they time out.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/145.0.0.0 Safari/537.36",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "en-US,en;q=0.5",
    "Referer": "https://www.nba.com/",
    "Sec-Ch-Ua": '"Not:A-Brand";v="99", "Google Chrome";v="145", "Chromium";v="145"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Fetch-Dest": "empty",
}
SEASONS = [2015, 2016, 2017, 2018, 2019, 2020, 2022, 2023, 2024, 2025]
LAST_DATE = "2025-03-20"
NO_CROWD = ("Toronto Raptors", "2021-12-31", "2022-02-12")     # home games without spectators
GAME_TYPES = "2456"          # third digit of the game id: regular, playoffs, play-in, cup final
MONTHS = [10, 11, 12, 1, 2, 3, 4]
# The paper's data took arena names from Basketball-Reference, which dates some changes of
# name differently. (NBA name, first season, last season, name in the paper)
ARENAS = [
    ("Capital One Arena", 2015, 2017, "Verizon Center"),
    ("Spectrum Center", 2015, 2016, "Time Warner Cable Arena"),
    ("Rocket Mortgage FieldHouse", 2019, 2019, "Quicken Loans Arena"),
    ("Rocket Mortgage FieldHouse", 2025, 2025, "Rocket Arena"),
    ("STAPLES Center", 2022, 2022, "Crypto.com Arena"),
    ("Footprint Center", 2022, 2022, "Phoenix Suns Arena"),
    ("PHX Arena", 2025, 2025, "Footprint Center"),
    ("Vivint Arena", 2022, 2022, "Vivint Smart Home Arena"),
    ("FTX Arena", 2023, 2023, "Kaseya Center"),
    ("Miami-Dade Arena", 2023, 2023, "Kaseya Center"),
    ("Amway Center", 2024, 2024, "Kia Center"),
    ("Arena Ciudad de Mexico", 2019, 2020, "Mexico City Arena"),
    ("Arena CDMX", 2024, 2025, "Mexico City Arena"),
    ("Accor Arena", 2023, 2025, "AccorHotels Arena"),
]


def team(t):
    """Full team name; the Clippers appear as both "LA" and "Los Angeles"."""
    return f"{t['teamCity']} {t['teamName']}".replace("LA Clippers", "Los Angeles Clippers")


def arena(name, season):
    return next((new for old, a, b, new in ARENAS if old == name and a <= season <= b), name)


def get(endpoint, pause, tries=5, **params):
    """JSON of one API call, after a pause; failed calls are repeated with longer waits."""
    for attempt in range(tries):
        time.sleep(pause if attempt == 0 else 10 * 2 ** (attempt - 1))
        try:
            r = requests.get(API + endpoint, params=params, headers=HEADERS, timeout=30)
            r.raise_for_status()
            return r.json()
        except (requests.RequestException, ValueError) as e:
            print(f"  {endpoint} {params}: {type(e).__name__} (try {attempt + 1}/{tries})", flush=True)
    raise SystemExit(f"{endpoint} failed {tries} times; run the script again to continue.")


def schedule(season, raw, pause):
    """The season's completed games, one row each."""
    path = raw / f"schedule_{season}.json"
    if not path.exists():
        label = f"{season - 1}-{season % 100:02d}"
        path.write_text(json.dumps(get("scheduleleaguev2", pause, LeagueID="00", Season=label)))
    rows = []
    for day in json.loads(path.read_text())["leagueSchedule"]["gameDates"]:
        for g in day["games"]:
            if g["gameId"][2] not in GAME_TYPES or g["gameStatus"] != 3:
                continue
            home, away = g["homeTeam"], g["awayTeam"]
            rows.append(dict(game_id=g["gameId"], season=season, tipoff=g["gameDateTimeEst"],
                             visitor_team_name=team(away), home_team_name=team(home),
                             arena_name=arena(g["arenaName"], season)))
    games = pd.DataFrame(rows).drop_duplicates("game_id")
    tip = pd.to_datetime(games.pop("tipoff").str.rstrip("Z"))         # Eastern time
    games["date_game"] = tip.dt.strftime("%Y-%m-%d")
    games["game_start_time"] = [f"{(t.hour - 1) % 12 + 1}:{t:%M}{'p' if t.hour >= 12 else 'a'}"
                                for t in tip]                        # "8:00p"
    games["start_hour"], games["day_of_week"] = tip.dt.hour, tip.dt.dayofweek
    games["month"], games["year"] = tip.dt.month, tip.dt.year
    # the year test drops the games of October 2020, which ended the 2019-20 season
    return games[games.month.isin(MONTHS) & (games.date_game <= LAST_DATE)
                 & (games.year == season - (games.month >= 10))]


def attendance(game_ids, raw, pause):
    """{game_id: attendance or None}; every answer is written to raw/attendance.csv at once."""
    path = raw / "attendance.csv"
    done = {}
    if path.exists():
        with open(path, newline="") as f:
            done = {r["game_id"]: r["attendance"] for r in csv.DictReader(f)}
    todo = [g for g in game_ids if g not in done]
    with open(path, "a", newline="") as f:
        out = csv.writer(f)
        if f.tell() == 0:
            out.writerow(["game_id", "attendance"])
        for i, g in enumerate(todo, 1):
            s = get("boxscoresummaryv3", pause, GameID=g, LeagueID="00")["boxScoreSummary"]
            done[g] = "" if s.get("attendance") is None else str(s["attendance"])
            out.writerow([g, done[g]])
            f.flush()
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)} games", flush=True)
    return {g: float(done[g]) if done[g] else None for g in game_ids}


def download(out, pause=0.5):
    files = {s: out / f"{s}.csv" for s in ("train", "val", "test")}
    if any(p.exists() for p in files.values()):
        raise SystemExit(f"{out} already holds a split; move it or choose another folder.")
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    games = pd.concat([schedule(s, raw, pause) for s in SEASONS], ignore_index=True)
    print(f"{len(games)} games in {len(SEASONS)} seasons", flush=True)
    games["attendance"] = games.game_id.map(attendance(list(games.game_id), raw, pause))
    home, first, last = NO_CROWD
    no_crowd = (games.home_team_name == home) & games.date_game.between(first, last)
    games.loc[(games.attendance == 0) & ~no_crowd, "attendance"] = None
    teams = {t: i for i, t in enumerate(sorted(games.home_team_name.unique()))}
    games["home_team"] = games.home_team_name.map(teams)
    games["visitor_team"] = games.visitor_team_name.map(teams)
    games = games.sort_values(["date_game", "game_id"])
    split = games.season.map(lambda s: "train" if s <= 2022 else "val" if s == 2023 else "test")
    for name, path in files.items():
        part = games[split == name]
        part.to_csv(path, index=False)
        print(f"{path}: {len(part)} games, {int(part.attendance.isna().sum())} without attendance")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "data" / "nba")
    ap.add_argument("--pause", type=float, default=0.5, help="seconds before each request")
    args = ap.parse_args()
    download(args.out, args.pause)
