"""Historical expected goals (xG) for seasons before football-data.co.uk included it.

The data comes from community archives on GitHub, pinned to fixed commits:
  2014-2020  Understat shots      (douglasbc/scraping-understat-dataset)
  2021-2022  Understat team logs  (vaastav/Fantasy-Premier-League)
  2023-2025  Opta xG per player   (vaastav/Fantasy-Premier-League)
"""
import csv
import io
import urllib.parse
from urllib.request import urlopen
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SHOTS_URL = ("https://raw.githubusercontent.com/douglasbc/scraping-understat-dataset/"
             "87960c218d873b63daabdd851e93adbecab77faa/datasets/epl/")
FPL_URL = ("https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/"
           "7ca01d3821a68ced454cd1f2195be40ed697629b/data/")
FIRST_YEAR, LAST_YEAR = 2014, 2025

# football-data name -> Understat name
UNDERSTAT = {
    "Man_City": "Manchester City",
    "Man_United": "Manchester United",
    "Newcastle": "Newcastle United",
    "Nott'm_Forest": "Nottingham Forest",
    "QPR": "Queens Park Rangers",
    "West_Brom": "West Bromwich Albion",
    "Wolves": "Wolverhampton Wanderers",
}
# FPL name -> football-data name
FPL = {"Man_Utd": "Man_United", "Spurs": "Tottenham", "Sheffield_Utd": "Sheffield_United"}


def xg_path(data_dir):
    return Path(data_dir) / "xg.csv"


def fetch(url):
    url = urllib.parse.quote(url, safe=":/")
    with urlopen(url, timeout=60) as response:
        return list(csv.DictReader(io.StringIO(response.read().decode("utf-8-sig", "replace"))))


def num(value):
    return int(float(value))


def from_shots(year, matches):
    """Sum Understat shot xG per match."""
    names = {v: k for k, v in UNDERSTAT.items()}
    team = lambda s: names.get(s, s.replace(" ", "_"))
    out = {}
    for r in fetch(f"{SHOTS_URL}shots_epl_{year % 100:02d}-{(year + 1) % 100:02d}.csv"):
        entry = out.setdefault((team(r["h_team"]), team(r["a_team"])),
                               [(num(r["h_goals"]), num(r["a_goals"])), [0.0, 0.0]])
        entry[1][r["h_a"] == "a"] += float(r["xG"])
    return out


def fpl_dir(year):
    return f"{FPL_URL}{year}-{(year + 1) % 100:02d}/"


def from_team_logs(year, matches):
    """Read each team's home matches from its Understat log."""
    teams = sorted({m["home"] for m in matches})
    url = lambda t: f"{fpl_dir(year)}understat/understat_{UNDERSTAT.get(t, t).replace(' ', '_')}.csv"
    with ThreadPoolExecutor(8) as pool:
        logs = dict(zip(teams, pool.map(lambda t: fetch(url(t)), teams)))
    out = {}
    for t, rows in logs.items():
        # Logs list matches in order, so pair them with the team's home fixtures.
        home_rows = sorted((r for r in rows if r["h_a"] == "h"), key=lambda r: r["date"])
        fixtures = [m for m in matches if m["home"] == t]
        if len(home_rows) != len(fixtures):
            continue
        for r, m in zip(home_rows, fixtures):
            out[(t, m["away"])] = [(num(r["scored"]), num(r["missed"])),
                                   [float(r["xG"]), float(r["xGA"])]]
    return out


def from_fpl(year, matches):
    """Sum player xG per team and match."""
    base = fpl_dir(year)
    clean = lambda s: FPL.get(s.replace(" ", "_"), s.replace(" ", "_"))
    teams = {r["id"]: clean(r["name"]) for r in fetch(base + "teams.csv")}
    totals, seen = defaultdict(lambda: [0.0, 0.0]), set()
    for r in fetch(base + "gws/merged_gw.csv"):
        key = (r["fixture"], r["element"])
        if key in seen:
            continue
        seen.add(key)
        totals[r["fixture"]][r["was_home"] != "True"] += float(r["expected_goals"] or 0)
    return {(teams[r["team_h"]], teams[r["team_a"]]):
            [(num(r["team_h_score"]), num(r["team_a_score"])), totals[r["id"]]]
            for r in fetch(base + "fixtures.csv") if r["id"] in totals}


def source_for(year):
    return from_shots if year <= 2020 else from_team_logs if year <= 2022 else from_fpl


def match_season(matches, found):
    """Keep entries whose teams and final score agree with the fixture list."""
    rows = []
    for m in matches:
        goals, xg = found.get((m["home"], m["away"]), (None, None))
        if goals == m["goals"]:
            rows.append((m["season"], m["home"], m["away"], f"{xg[0]:.3f}", f"{xg[1]:.3f}"))
    return rows


def download(data_dir, matches):
    """Build data/xg.csv once. Seasons that fail are skipped with a warning."""
    path = xg_path(data_dir)
    if path.is_file():
        return
    print("downloading historical xG")
    rows, complete = [], True
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        season = [m for m in matches if m["year"] == year]
        if not season:
            continue
        try:
            got = match_season(season, source_for(year)(year, season))
        except (OSError, KeyError, ValueError) as exc:
            print(f"warning: no xG for {year}: {exc!r}")
            got = []
        if len(got) < len(season):
            print(f"warning: xG covers {len(got)} of {len(season)} matches in {year}")
        complete &= len(got) >= 0.95 * len(season)
        rows += got
    if not complete:
        print("warning: historical xG is incomplete and was not saved; run `make data` to retry")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["season", "home", "away", "home_xg", "away_xg"])
        writer.writerows(rows)


def load(data_dir):
    path = xg_path(data_dir)
    if not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as f:
        return {(r["season"], r["home"], r["away"]): (float(r["home_xg"]), float(r["away_xg"]))
                for r in csv.DictReader(f)}
