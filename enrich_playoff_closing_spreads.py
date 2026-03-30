#!/usr/bin/env python3
"""
Download nflverse schedules (includes closing-style spread_line) and merge into
playoff_data_injuries_added.csv.

Adds columns (all from closing lines in nflverse games file):
  - closing_spread_game_id
  - closing_spread_home_line   (expected home margin: favorite shows positive)
  - closing_spread_team_is_home
  - closing_spread_expected_margin_team
  - closing_spread_actual_margin_team
  - closing_spread_margin_vs_expected  (actual minus expected; + = beat the number)
  - closing_spread_beat_expectation    (1 = covered / beat line, 0 = did not, NaN = push)

Run:  python3 enrich_playoff_closing_spreads.py

Requires: pandas, pyarrow (for parquet). Uses urllib — no nfl_data_py.
"""

from __future__ import annotations

import ssl
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
CSV_PATH = ROOT / "playoff_data_injuries_added.csv"
GAMES_URL = "https://github.com/nflverse/nflverse-data/releases/download/schedules/games.parquet"
CACHE_PATH = ROOT / "data" / "nflverse_games.parquet"

ROUND_MAP = {
    "wildcard": "WC",
    "division": "DIV",
    "confchamp": "CON",
    "superbowl": "SB",
}

# CSV abbreviations -> nflverse game file abbreviations
ABBREV_TO_NFLVERSE = {
    "SL": "STL",
    "LAR": "LA",
}


def normalize_round(s: str) -> str | None:
    key = str(s).strip().lower().replace(" ", "")
    return ROUND_MAP.get(key)


def nflverse_abbr(abbr: str) -> str:
    a = str(abbr).strip()
    return ABBREV_TO_NFLVERSE.get(a, a)


def download_games_parquet() -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ctx = ssl.create_default_context()
    req = urllib.request.Request(GAMES_URL, headers={"User-Agent": "rest-vs-rust-enrich/1.0"})
    with urllib.request.urlopen(req, context=ctx, timeout=120) as resp:
        CACHE_PATH.write_bytes(resp.read())


def load_games(use_cache: bool = True) -> pd.DataFrame:
    if use_cache and CACHE_PATH.exists():
        return pd.read_parquet(CACHE_PATH)
    download_games_parquet()
    return pd.read_parquet(CACHE_PATH)


def ats_result(is_home: bool, result_home_minus_away: float, spread_line: float) -> float:
    """1 = beat closing expectation (cover), 0 = did not, NaN = push on integer line."""
    if pd.isna(result_home_minus_away) or pd.isna(spread_line):
        return np.nan
    r = float(result_home_minus_away)
    s = float(spread_line)
    if is_home:
        if r > s:
            return 1.0
        if r < s:
            return 0.0
    else:
        if r < s:
            return 1.0
        if r > s:
            return 0.0
    # push
    if abs(r - s) < 1e-9:
        return np.nan
    return np.nan


def enrich_dataframe(df: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    rows = []

    for _, row in out.iterrows():
        season = int(row["year_x"])
        gt = normalize_round(row["first_playoff_round"])
        if gt is None:
            rows.append(
                {
                    "closing_spread_game_id": pd.NA,
                    "closing_spread_home_line": np.nan,
                    "closing_spread_team_is_home": np.nan,
                    "closing_spread_expected_margin_team": np.nan,
                    "closing_spread_actual_margin_team": np.nan,
                    "closing_spread_margin_vs_expected": np.nan,
                    "closing_spread_beat_expectation": np.nan,
                }
            )
            continue

        tm = nflverse_abbr(row["abbreviation"])
        g = games.loc[
            (games["season"] == season)
            & (games["game_type"] == gt)
            & ((games["home_team"] == tm) | (games["away_team"] == tm))
        ]
        if len(g) != 1:
            rows.append(
                {
                    "closing_spread_game_id": pd.NA,
                    "closing_spread_home_line": np.nan,
                    "closing_spread_team_is_home": np.nan,
                    "closing_spread_expected_margin_team": np.nan,
                    "closing_spread_actual_margin_team": np.nan,
                    "closing_spread_margin_vs_expected": np.nan,
                    "closing_spread_beat_expectation": np.nan,
                }
            )
            continue

        game = g.iloc[0]
        spread_line = float(game["spread_line"]) if pd.notna(game["spread_line"]) else np.nan
        is_home = bool(game["home_team"] == tm)
        hs = game["home_score"]
        aws = game["away_score"]
        if pd.isna(hs) or pd.isna(aws) or pd.isna(spread_line):
            rows.append(
                {
                    "closing_spread_game_id": game["game_id"],
                    "closing_spread_home_line": spread_line,
                    "closing_spread_team_is_home": float(is_home),
                    "closing_spread_expected_margin_team": np.nan,
                    "closing_spread_actual_margin_team": np.nan,
                    "closing_spread_margin_vs_expected": np.nan,
                    "closing_spread_beat_expectation": np.nan,
                }
            )
            continue

        result = float(hs - aws)
        actual_team = result if is_home else -result
        expected_team = spread_line if is_home else -spread_line
        vs_exp = actual_team - expected_team
        beat = ats_result(is_home, result, spread_line)

        rows.append(
            {
                "closing_spread_game_id": game["game_id"],
                "closing_spread_home_line": spread_line,
                "closing_spread_team_is_home": float(is_home),
                "closing_spread_expected_margin_team": expected_team,
                "closing_spread_actual_margin_team": actual_team,
                "closing_spread_margin_vs_expected": vs_exp,
                "closing_spread_beat_expectation": beat,
            }
        )

    extra = pd.DataFrame(rows, index=out.index)
    for c in extra.columns:
        out[c] = extra[c]
    return out


def main() -> None:
    if not CSV_PATH.exists():
        raise SystemExit(f"Missing {CSV_PATH}")
    df = pd.read_csv(CSV_PATH)
    games = load_games()
    merged = enrich_dataframe(df, games)
    backup = CSV_PATH.with_suffix(".csv.before_spreads")
    if not backup.exists():
        backup.write_bytes(CSV_PATH.read_bytes())
        print(f"Backup saved to {backup}")
    merged.to_csv(CSV_PATH, index=False)
    ok = merged["closing_spread_margin_vs_expected"].notna().sum()
    print(f"Wrote {CSV_PATH} — {ok} / {len(merged)} rows have spread vs expectation.")


if __name__ == "__main__":
    main()
