import csv
import datetime
import sys
from pathlib import Path

# usage: python3 prepare.py [data_dir]
# Reads <data_dir>/E0_<season>.csv for 1415..2627, writing dev.txt and all.txt.

REQUIRED_HEADERS = ("Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR")


def fail(msg: str) -> int:
    print(f"error: {msg}", file=sys.stderr)
    return 1


def read_rows(path: Path):
    for enc in ("utf-8-sig", "cp1252"):
        try:
            with path.open(encoding=enc, newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = reader.fieldnames
                if not fieldnames:
                    raise ValueError(f"{path}: empty CSV or missing header row")
                missing = [h for h in REQUIRED_HEADERS if h not in fieldnames]
                if missing:
                    raise ValueError(
                        f"{path}: missing required CSV header(s): {', '.join(missing)}"
                    )
                return list(reader)
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Could not decode {path} as UTF-8 or cp1252")


def parse_date(raw: str) -> str:
    d = raw.strip()
    parts = d.split("/")
    fmt = "%d/%m/%Y" if len(parts) == 3 and len(parts[2]) == 4 else "%d/%m/%y"
    return datetime.datetime.strptime(d, fmt).date().isoformat()


def clean_team(raw: str) -> str:
    return "_".join(raw.strip().split())


def main() -> int:
    data = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
    matches = []
    for i in range(13):
        year = 14 + i
        season = f"{year:02d}{year + 1:02d}"
        path = data / f"E0_{season}.csv"
        if not path.is_file():
            return fail(
                f"missing {path} (download E0_{season}.csv from football-data.co.uk; see README.md)"
            )
        try:
            rows = read_rows(path)
        except ValueError as exc:
            return fail(str(exc))
        for idx, r in enumerate(rows):
            home = clean_team(r.get("HomeTeam") or "")
            away = clean_team(r.get("AwayTeam") or "")
            raw_date = (r.get("Date") or "").strip()
            raw_hg = (r.get("FTHG") or "").strip()
            raw_ag = (r.get("FTAG") or "").strip()
            ftr = (r.get("FTR") or "").strip()
            if not any((home, away, raw_date, raw_hg, raw_ag, ftr)):
                continue  # blank row
            if home and away and raw_date and not raw_hg and not raw_ag and not ftr:
                continue  # unplayed match
            if not home or not away or not raw_date or not raw_hg or not raw_ag or not ftr:
                return fail(f"{path} row {idx + 2}: incomplete match row")
            try:
                date = parse_date(raw_date)
                hg = int(raw_hg)
                ag = int(raw_ag)
            except ValueError as exc:
                return fail(f"{path} row {idx + 2}: {exc}")
            if hg < 0 or ag < 0 or ftr not in ("H", "D", "A"):
                return fail(
                    f"{path} row {idx + 2}: invalid score/result ({hg}-{ag} {ftr})"
                )
            expected_ftr = "H" if hg > ag else "D" if hg == ag else "A"
            if ftr != expected_ftr:
                return fail(
                    f"{path} row {idx + 2}: FTR={ftr} disagrees with score {hg}-{ag}"
                )
            line = f"{season} {date} {home} {away} {hg} {ag} {ftr}\n"
            matches.append((date, season, idx, line))

    matches.sort()
    with open("dev.txt", "w", encoding="utf-8", newline="\n") as dev, open(
        "all.txt", "w", encoding="utf-8", newline="\n"
    ) as all_matches:
        for _, season, _, line in matches:
            all_matches.write(line)
            if season <= "2425":
                dev.write(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
