"""Apply data/raw/college_production_backfill.csv to a rookie-inputs frame.

The backfill fills college inputs that the build scripts leave blank:
college_dominator_final_year (WR), college_dominator_career (RB),
breakout_age (WR), forty_time and weight (RB). It only fills cells that
are blank, so a value a build script computed from its own sources always
wins, and rerunning build_rookie_inputs.py / build_backtest_rookie_inputs.py
keeps the backfill instead of wiping it.

How the backfill was made (2026-12-14):
  - Yards: cfbfastR play-by-play player stats (sportsdataverse/cfbfastR-data,
    player_stats/csv, 2016-2025 seasons). Player yards = receptions or rushes
    credited to him; team yards = the team's completions or rushes in the
    same data. Yards-only share, same simplification as the rest of the repo
    (no TDs).
  - WR dominator: final college season. If he played under half his team's
    games that season (injury), his last full season is used instead; the
    source column says so.
  - RB dominator: career, all seasons summed (player rushing yards / team
    rushing yards). Seasons with under 8 of the team's games in the data
    (5 in 2020) are skipped as incomplete (mostly FCS).
  - Breakout age (WR): first season at a 20%+ dominator
    (BREAKOUT_DOMINATOR_THRESHOLD["WR"]), age on Sep 1 of that season from
    nflverse birth dates (Kaden Prather's from ESPN). Players who never
    reached 20% are left blank, which the model scores as "none" (20).
  - forty_time / weight (RB): nflverse combine.csv.
  - Checked against 20 WRs that already had a dominator from official
    totals: median difference 0.75 points, most within 2.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from draftkit.data_pipeline import normalize_player_name

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKFILL_CSV = REPO_ROOT / "data" / "raw" / "college_production_backfill.csv"
BACKFILL_COLUMNS = ["college_dominator_final_year", "college_dominator_career", "breakout_age", "forty_time", "weight"]


def apply_college_backfill(df: pd.DataFrame, path: Path = BACKFILL_CSV) -> pd.DataFrame:
    """Fill blank BACKFILL_COLUMNS in df from the backfill file, matched on
    normalized player name + draft_season. Never overwrites a value."""
    if not Path(path).exists():
        return df
    bf = pd.read_csv(path)
    bf["_key"] = bf["player_name"].apply(normalize_player_name) + "|" + bf["draft_season"].astype(int).astype(str)
    bf = bf.drop_duplicates("_key").set_index("_key")
    out = df.copy()
    keys = out["player_name"].apply(normalize_player_name) + "|" + out["draft_season"].astype(int).astype(str)
    for col in BACKFILL_COLUMNS:
        if col not in out.columns:
            continue
        fill = keys.map(bf[col]) if col in bf.columns else None
        if fill is None:
            continue
        out[col] = out[col].where(out[col].notna(), fill)
    return out


__all__ = ["BACKFILL_CSV", "BACKFILL_COLUMNS", "apply_college_backfill"]
