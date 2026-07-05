"""
build_db.py — Import Cricsheet JSON data into PostgreSQL.

Reads all JSON match files from scripts/cricsheet_data/all/
and imports Test, ODI, T20I, and IPL matches only.
Safe to re-run — all inserts use ON CONFLICT DO NOTHING.

Usage:
    python scripts/build_db.py                    # import everything
    python scripts/build_db.py --format Test      # single format
    python scripts/build_db.py --format IPL       # IPL only
    python scripts/build_db.py --limit 100        # first 100 matches (testing)

Environment variables (scripts/.env):
    DATABASE_URL — postgresql://cricket_user:cricket_pass@localhost:5432/cricket
"""

import asyncio
import argparse
import json
import logging
import os
import sys
from pathlib import Path
from datetime import date

import asyncpg
from dotenv import load_dotenv

# Load scripts/.env
_scripts_dir = Path(__file__).parent
load_dotenv(_scripts_dir / ".env")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

# ── Config ───────────────────────────────────────────────────
DATA_DIR = _scripts_dir / "cricsheet_data" / "all"

# Cricsheet match_type values we care about
# Test, ODI, T20I are international formats
# T20 covers IPL and other T20 leagues — we filter by event name for IPL
ALLOWED_TYPES = {"Test", "ODI", "T20I", "IT20", "T20"}

# Tournament names from Cricsheet that map to IPL
IPL_NAMES = {"Indian Premier League", "IPL"}


# ════════════════════════════════════════════════════════════
# Helpers
# ════════════════════════════════════════════════════════════

def _parse_date(val) -> date | None:
    if not val:
        return None
    try:
        if isinstance(val, list):
            val = val[0]
        return date.fromisoformat(str(val)[:10])
    except (ValueError, TypeError):
        return None


def _safe_int(val) -> int | None:
    try:
        return int(val) if val is not None else None
    except (ValueError, TypeError):
        return None


def _safe_float(val) -> float | None:
    try:
        return float(val) if val is not None else None
    except (ValueError, TypeError):
        return None


def _normalize_match_type(info: dict) -> str | None:
    """
    Convert Cricsheet match_type to our canonical format name.
    Returns None if we should skip this match.
    """
    raw_type = info.get("match_type", "")
    event = info.get("event", {})
    event_name = ""
    if isinstance(event, dict):
        event_name = event.get("name", "")

    # IPL is stored as match_type=T20 with event.name=Indian Premier League
    if raw_type == "T20" and event_name in IPL_NAMES:
        return "IPL"

    # IT20 = International T20 — same as T20I
    if raw_type == "IT20":
        return "T20I"

    if raw_type in {"Test", "ODI", "T20I"}:
        return raw_type

    # Skip everything else (club cricket, women's leagues, etc.)
    return None


def _get_winner(info: dict) -> tuple[str | None, int | None, int | None]:
    """
    Extract winner, win_by_runs, win_by_wickets from match info.
    Returns (winner, win_by_runs, win_by_wickets).
    """
    outcome = info.get("outcome", {})
    if not isinstance(outcome, dict):
        return None, None, None

    winner = outcome.get("winner")
    by = outcome.get("by", {})
    win_by_runs = None
    win_by_wickets = None

    if isinstance(by, dict):
        win_by_runs = _safe_int(by.get("runs"))
        win_by_wickets = _safe_int(by.get("wickets"))

    # Handle draws, ties, no results
    if not winner:
        result = outcome.get("result", "")
        if result in ("tie", "draw", "no result"):
            winner = result.title()

    return winner, win_by_runs, win_by_wickets


def _get_player_of_match(info: dict) -> str | None:
    pom = info.get("player_of_match", [])
    if isinstance(pom, list) and pom:
        return pom[0]
    if isinstance(pom, str):
        return pom
    return None


# ════════════════════════════════════════════════════════════
# Database upsert functions
# ════════════════════════════════════════════════════════════

async def upsert_venue(conn: asyncpg.Connection, info: dict) -> int | None:
    venue_name = info.get("venue")
    city = info.get("city")
    if not venue_name:
        return None

    # Use city from info or extract from venue name
    row = await conn.fetchrow(
        """
        INSERT INTO venues(name, city, country)
        VALUES($1, $2, $3)
        ON CONFLICT (name, city) DO UPDATE SET city=EXCLUDED.city
        RETURNING venue_id
        """,
        venue_name,
        city or "",
        info.get("team_type", ""),
    )
    return row["venue_id"] if row else None


async def upsert_players(conn: asyncpg.Connection, info: dict) -> None:
    """
    Upsert all players from the match registry.
    Cricsheet provides a registry mapping player name → unique id.
    """
    registry = info.get("registry", {}).get("people", {})
    # registry = {"player name": "uuid", ...}
    for player_name, player_id in registry.items():
        await conn.execute(
            """
            INSERT INTO players(player_id, name)
            VALUES($1, $2)
            ON CONFLICT (player_id) DO NOTHING
            """,
            player_id,
            player_name,
        )


async def upsert_match(
    conn: asyncpg.Connection,
    match_id: str,
    info: dict,
    match_type: str,
    venue_id: int | None,
) -> None:
    teams = info.get("teams", [])
    team1 = teams[0] if len(teams) > 0 else ""
    team2 = teams[1] if len(teams) > 1 else ""

    toss = info.get("toss", {})
    toss_winner = toss.get("winner") if isinstance(toss, dict) else None
    toss_decision = toss.get("decision") if isinstance(toss, dict) else None

    winner, win_by_runs, win_by_wickets = _get_winner(info)
    pom = _get_player_of_match(info)

    # Extract tournament name
    event = info.get("event", {})
    tournament = ""
    if isinstance(event, dict):
        tournament = event.get("name", "")
    match_number = None
    if isinstance(event, dict):
        match_number = _safe_int(event.get("match_number"))

    # Date — Cricsheet stores as list for multi-day matches
    raw_dates = info.get("dates", [])
    match_date = _parse_date(raw_dates[0] if raw_dates else None)

    season = info.get("season", "")
    if isinstance(season, list):
        season = season[0] if season else ""

    await conn.execute(
        """
        INSERT INTO matches(
            match_id, match_type, season, date, venue_id,
            team1, team2, toss_winner, toss_decision,
            winner, win_by_runs, win_by_wickets,
            player_of_match, tournament, match_number
        ) VALUES($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15)
        ON CONFLICT (match_id) DO NOTHING
        """,
        match_id, match_type, str(season), match_date, venue_id,
        team1, team2, toss_winner, toss_decision,
        winner, win_by_runs, win_by_wickets,
        pom, tournament, match_number,
    )


async def upsert_innings_and_scores(
    conn: asyncpg.Connection,
    match_id: str,
    innings_list: list,
) -> None:
    """
    Process all innings in a match.
    Builds batting and bowling aggregates from ball-by-ball data.
    """
    for innings_num, innings_data in enumerate(innings_list, start=1):
        batting_team = innings_data.get("team", "")
        overs_data = innings_data.get("overs", [])

        # ── Aggregate batting and bowling from deliveries ──
        # Structure: {player_name: {runs, balls, fours, sixes, ...}}
        batting_stats: dict[str, dict] = {}
        bowling_stats: dict[str, dict] = {}
        deliveries_to_insert = []

        total_runs = 0
        total_wickets = 0
        total_overs = 0.0
        extras_total = 0

        for over_data in overs_data:
            over_num = over_data.get("over", 0)
            total_overs = over_num + 1

            for ball_num, delivery in enumerate(over_data.get("deliveries", []), start=1):
                batter = delivery.get("batter", "")
                bowler = delivery.get("bowler", "")
                non_striker = delivery.get("non_striker", "")

                runs = delivery.get("runs", {})
                batter_runs = _safe_int(runs.get("batter", 0)) or 0
                extras = _safe_int(runs.get("extras", 0)) or 0
                total_delivery_runs = _safe_int(runs.get("total", 0)) or 0

                extras_total += extras
                total_runs += total_delivery_runs

                # Batting aggregation
                if batter not in batting_stats:
                    batting_stats[batter] = {
                        "runs": 0, "balls": 0,
                        "fours": 0, "sixes": 0,
                        "dismissed": False,
                        "dismissal_kind": None,
                        "bowler": None,
                        "fielder": None,
                    }
                batting_stats[batter]["runs"] += batter_runs
                batting_stats[batter]["balls"] += 1
                if batter_runs == 4:
                    batting_stats[batter]["fours"] += 1
                if batter_runs == 6:
                    batting_stats[batter]["sixes"] += 1

                # Bowling aggregation
                # Don't count wides/no-balls as legal deliveries for overs
                extras_detail = delivery.get("extras", {})
                is_wide = "wides" in extras_detail
                is_noball = "noballs" in extras_detail

                if bowler not in bowling_stats:
                    bowling_stats[bowler] = {
                        "legal_balls": 0, "runs": 0, "wickets": 0,
                        "wides": 0, "no_balls": 0, "maidens": 0,
                    }
                bowling_stats[bowler]["runs"] += total_delivery_runs
                if is_wide:
                    bowling_stats[bowler]["wides"] += 1
                elif is_noball:
                    bowling_stats[bowler]["no_balls"] += 1
                else:
                    bowling_stats[bowler]["legal_balls"] += 1

                # Wickets
                wickets = delivery.get("wickets", [])
                wicket_fell = len(wickets) > 0
                wicket_kind = None
                player_out = None

                if wicket_fell:
                    total_wickets += len(wickets)
                    for wicket in wickets:
                        player_out = wicket.get("player_out", "")
                        wicket_kind = wicket.get("kind", "")
                        fielders = wicket.get("fielders", [])
                        fielder = fielders[0].get("name") if fielders else None

                        # Mark batter as dismissed
                        if player_out in batting_stats:
                            batting_stats[player_out]["dismissed"] = True
                            batting_stats[player_out]["dismissal_kind"] = wicket_kind
                            batting_stats[player_out]["bowler"] = bowler
                            batting_stats[player_out]["fielder"] = fielder

                        # Credit wicket to bowler (not run outs)
                        if wicket_kind not in ("run out", "retired hurt", "obstructing the field"):
                            bowling_stats[bowler]["wickets"] += 1

                # Store delivery for bulk insert
                deliveries_to_insert.append((
                    match_id, innings_num, over_num, ball_num,
                    batter, bowler, non_striker,
                    batter_runs, extras, total_delivery_runs,
                    wicket_fell, wicket_kind, player_out,
                ))

        # ── Insert innings ──
        row = await conn.fetchrow(
            """
            INSERT INTO innings(
                match_id, innings_number, batting_team, bowling_team,
                total_runs, total_wickets, total_overs, extras
            ) VALUES($1,$2,$3,$4,$5,$6,$7,$8)
            ON CONFLICT (match_id, innings_number) DO UPDATE SET
                total_runs=EXCLUDED.total_runs,
                total_wickets=EXCLUDED.total_wickets
            RETURNING innings_id
            """,
            match_id, innings_num, batting_team,
            innings_data.get("bowling_team", ""),
            total_runs, total_wickets,
            round(total_overs, 1), extras_total,
        )
        if not row:
            continue
        innings_id = row["innings_id"]

        # ── Insert batting rows ──
        for pos, (player_name, stats) in enumerate(batting_stats.items(), start=1):
            balls = stats["balls"]
            runs = stats["runs"]
            sr = round((runs / balls * 100), 2) if balls > 0 else 0.0

            await conn.execute(
                """
                INSERT INTO batting(
                    innings_id, match_id, player_id, player_name, team,
                    runs, balls, fours, sixes, strike_rate,
                    dismissed, dismissal_kind, bowler, fielder, batting_position
                ) VALUES(
                    $1,$2,
                    (SELECT player_id FROM players WHERE name=$3 LIMIT 1),
                    $3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14
                )
                ON CONFLICT (innings_id, player_id) DO NOTHING
                """,
                innings_id, match_id, player_name, batting_team,
                runs, balls, stats["fours"], stats["sixes"], sr,
                stats["dismissed"], stats["dismissal_kind"],
                stats["bowler"], stats["fielder"], pos,
            )

        # ── Insert bowling rows ──
        for player_name, stats in bowling_stats.items():
            legal_balls = stats["legal_balls"]
            overs = legal_balls // 6 + (legal_balls % 6) / 10
            runs = stats["runs"]
            economy = round(runs / (legal_balls / 6), 2) if legal_balls >= 6 else 0.0

            await conn.execute(
                """
                INSERT INTO bowling(
                    innings_id, match_id, player_id, player_name, team,
                    overs, runs_conceded, wickets, economy, wides, no_balls
                ) VALUES(
                    $1,$2,
                    (SELECT player_id FROM players WHERE name=$3 LIMIT 1),
                    $3,$4,$5,$6,$7,$8,$9,$10
                )
                ON CONFLICT (innings_id, player_id) DO NOTHING
                """,
                innings_id, match_id, player_name,
                innings_data.get("bowling_team", ""),
                round(overs, 1), runs, stats["wickets"],
                economy, stats["wides"], stats["no_balls"],
            )

        # ── Bulk insert deliveries ──
        if deliveries_to_insert:
            await conn.executemany(
                """
                INSERT INTO deliveries(
                    match_id, innings_id, over_number, ball_number,
                    batter, bowler, non_striker,
                    runs_batter, runs_extras, runs_total,
                    wicket, wicket_kind, player_out
                ) VALUES(
                    $1,
                    (SELECT innings_id FROM innings
                     WHERE match_id=$1 AND innings_number=$2 LIMIT 1),
                    $3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13
                )
                ON CONFLICT (innings_id, over_number, ball_number) DO NOTHING
                """,
                deliveries_to_insert,
            )


# ════════════════════════════════════════════════════════════
# Main import loop
# ════════════════════════════════════════════════════════════

async def import_match(conn: asyncpg.Connection, filepath: Path) -> str:
    """
    Import a single Cricsheet JSON match file.
    Returns "imported", "skipped", or "error".
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        log.warning("Failed to read %s: %s", filepath.name, e)
        return "error"

    info = data.get("info", {})
    match_type = _normalize_match_type(info)

    # Skip formats we don't want
    if match_type is None:
        return "skipped"

    # Skip women's matches for now — can add later
    gender = info.get("gender", "male")
    if gender != "male":
        return "skipped"

    # Match ID is the filename without extension
    match_id = filepath.stem

    # Check if already imported
    exists = await conn.fetchval(
        "SELECT 1 FROM matches WHERE match_id=$1", match_id
    )
    if exists:
        return "skipped"

    try:
        async with conn.transaction():
            venue_id = await upsert_venue(conn, info)
            await upsert_players(conn, info)
            await upsert_match(conn, match_id, info, match_type, venue_id)
            innings_list = data.get("innings", [])
            await upsert_innings_and_scores(conn, match_id, innings_list)
        return "imported"
    except Exception as e:
        log.warning("Failed to import %s: %s", filepath.name, e)
        return "error"


async def main(filter_format: str | None = None, limit: int | None = None) -> None:
    db_url = os.environ.get("DATABASE_URL", "")
    if not db_url:
        log.error("DATABASE_URL not set in scripts/.env")
        sys.exit(1)

    if not DATA_DIR.exists():
        log.error("Data directory not found: %s", DATA_DIR)
        log.error("Download from cricsheet.org and extract to scripts/cricsheet_data/all/")
        sys.exit(1)

    # Get all JSON files
    files = sorted(DATA_DIR.glob("*.json"))
    if not files:
        log.error("No JSON files found in %s", DATA_DIR)
        sys.exit(1)

    if limit:
        files = files[:limit]

    log.info("Found %d JSON files", len(files))
    log.info("Filter: %s", filter_format or "Test + ODI + T20I + IPL")

    conn = await asyncpg.connect(db_url)
    log.info("Connected to database")

    imported = 0
    skipped = 0
    errors = 0

    for i, filepath in enumerate(files, start=1):
        result = await import_match(conn, filepath)

        if result == "imported":
            imported += 1
        elif result == "skipped":
            skipped += 1
        else:
            errors += 1

        # Progress every 500 files
        if i % 500 == 0:
            log.info(
                "Progress: %d/%d — imported=%d skipped=%d errors=%d",
                i, len(files), imported, skipped, errors,
            )

    await conn.close()

    log.info("=" * 50)
    log.info("Import complete")
    log.info("  Imported : %d matches", imported)
    log.info("  Skipped  : %d matches", skipped)
    log.info("  Errors   : %d matches", errors)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Import Cricsheet data into PostgreSQL")
    parser.add_argument(
        "--format",
        choices=["Test", "ODI", "T20I", "IPL"],
        help="Import only this format",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Only process first N files (for testing)",
    )
    args = parser.parse_args()
    asyncio.run(main(args.format, args.limit))