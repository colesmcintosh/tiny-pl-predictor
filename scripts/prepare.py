#!/usr/bin/env python3
"""Download Premier League CSVs from football-data.co.uk and convert them for the harness.

usage: python3 scripts/prepare.py [--download] [--data DIR] [--out FILE]
"""
import argparse
import csv
import datetime
import sys
import urllib.request
from pathlib import Path

import xg

# Seasons are named by the year they start in. All split settings live here.
FIRST_SEASON = 2014  # warm-up history only
DEV_START = 2015  # seasons used to choose the model
TEST_START = 2025  # held-out seasons

URL = "https://www.football-data.co.uk/mmz4281/{code}/E0.csv"
REQUIRED_HEADERS = ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR")


def season_code(year):
    """2024 -> '2425'"""
    return f"{year % 100:02d}{(year + 1) % 100:02d}"


def current_season(today=None):
    today = today or datetime.date.today()
    return today.year if today.month >= 8 else today.year - 1


def csv_path(data_dir, year):
    return Path(data_dir) / f"E0_{season_code(year)}.csv"


def available_seasons(data_dir):
    """Consecutive seasons present on disk, starting at FIRST_SEASON."""
    years = []
    while csv_path(data_dir, FIRST_SEASON + len(years)).is_file():
        years.append(FIRST_SEASON + len(years))
    if not years:
        raise ValueError(f"missing {csv_path(data_dir, FIRST_SEASON)} (run `make data` first)")
    return years


def download(data_dir):
    """Fetch missing seasons and refresh the current one."""
    Path(data_dir).mkdir(parents=True, exist_ok=True)
    latest = current_season()
    for year in range(FIRST_SEASON, latest + 1):
        path = csv_path(data_dir, year)
        if path.is_file() and year < latest:
            continue
        url = URL.format(code=season_code(year))
        print(f"downloading {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "tiny-pl-predictor"})
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                body = response.read()
        except OSError as exc:
            # The new season's file appears only after its first matches.
            if year == latest and getattr(exc, "code", None) in (300, 404):
                print(f"no data yet for {season_code(year)}")
                continue
            raise ValueError(f"could not download {url}: {exc}") from exc
        if b"HomeTeam" not in body[:500]:
            if year == latest and not path.is_file():
                print(f"no data yet for {season_code(year)}")
                continue
            raise ValueError(f"{url} did not return a CSV file")
        path.write_bytes(body)


def read_rows(path):
    raw = Path(path).read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = raw.decode("cp1252", errors="replace")
    reader = csv.DictReader(text.splitlines())
    if not reader.fieldnames:
        raise ValueError(f"{path}: empty CSV or missing header row")
    missing = [h for h in REQUIRED_HEADERS if h not in reader.fieldnames]
    if missing:
        raise ValueError(f"{path}: missing required CSV header(s): {', '.join(missing)}")
    return list(reader)


def parse_date(raw):
    fmt = "%d/%m/%Y" if len(raw.split("/")[-1]) == 4 else "%d/%m/%y"
    return datetime.datetime.strptime(raw, fmt).date().isoformat()


def clean_team(raw):
    return "_".join(raw.split())


def parse_xg(row):
    try:
        values = (float(row["HxG"]), float(row["AxG"]))
    except (KeyError, TypeError, ValueError):
        return None
    return values if all(0 <= v < 100 for v in values) else None


def load_matches(data_dir):
    """Return finished matches in chronological order, each with its raw CSV row."""
    matches = []
    archived_xg = xg.load(data_dir)
    for year in available_seasons(data_dir):
        path = csv_path(data_dir, year)
        for line_no, row in enumerate(read_rows(path), start=2):
            date, home, away, hg, ag, result = ((row.get(h) or "").strip() for h in REQUIRED_HEADERS)
            if not any((hg, ag, result)):
                continue  # blank row or unplayed match
            where = f"{path} row {line_no}"
            if not all((date, home, away, hg, ag, result)):
                raise ValueError(f"{where}: incomplete match row")
            try:
                date, hg, ag = parse_date(date), int(hg), int(ag)
            except ValueError as exc:
                raise ValueError(f"{where}: {exc}") from exc
            if hg < 0 or ag < 0:
                raise ValueError(f"{where}: negative score {hg}-{ag}")
            if result != ("H" if hg > ag else "D" if hg == ag else "A"):
                raise ValueError(f"{where}: FTR={result} disagrees with score {hg}-{ag}")
            shots = [(row.get(k) or "").strip() for k in ("HST", "AST")]
            home, away = clean_team(home), clean_team(away)
            matches.append({
                "year": year,
                "season": season_code(year),
                "date": date,
                "home": home,
                "away": away,
                "goals": (hg, ag),
                "result": result,
                "shots": tuple(map(int, shots)) if all(s.isdigit() for s in shots) else None,
                "xg": parse_xg(row) or archived_xg.get((season_code(year), home, away)),
                "raw": row,
            })
    matches.sort(key=lambda m: m["date"])  # stable, so CSV order holds within a day
    return matches


def format_match(m):
    fields = [m["season"], m["date"], m["home"], m["away"], *m["goals"], m["result"]]
    if m["shots"]:
        fields += m["shots"]
        fields += [f"{v:.3f}" for v in m.get("xg") or ()]
    return " ".join(map(str, fields)) + "\n"


def write_matches(matches, out):
    Path(out).write_text("".join(map(format_match, matches)), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--download", action="store_true", help="fetch missing and current seasons")
    parser.add_argument("--data", default="data", help="directory of E0_<season>.csv files")
    parser.add_argument("--out", default="data/matches.txt", help="output file")
    args = parser.parse_args()
    try:
        if args.download:
            download(args.data)
            xg.download(args.data, load_matches(args.data))
        matches = load_matches(args.data)
        write_matches(matches, args.out)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    with_xg = sum(1 for m in matches if m["xg"] and m["shots"])
    print(f"wrote {len(matches)} matches ({with_xg} with xG) through "
          f"{matches[-1]['date'] if matches else '-'} to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
