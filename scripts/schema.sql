-- =============================================================================
-- Cricket Agent — PostgreSQL Schema
-- Covers: Test, ODI, T20I, IPL (ball-by-ball from Cricsheet)
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- =============================================================================
-- Reference tables
-- =============================================================================

CREATE TABLE IF NOT EXISTS players (
    player_id       TEXT PRIMARY KEY,   -- cricsheet player id (uuid)
    name            TEXT NOT NULL,
    country         TEXT,
    batting_style   TEXT,               -- e.g. "Right-hand bat"
    bowling_style   TEXT,               -- e.g. "Right-arm fast"
    role            TEXT                -- Batter / Bowler / All-rounder / WK
);

CREATE TABLE IF NOT EXISTS teams (
    team_id         SERIAL PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    country         TEXT,
    team_type       TEXT                -- national / franchise
);

CREATE TABLE IF NOT EXISTS venues (
    venue_id        SERIAL PRIMARY KEY,
    name            TEXT NOT NULL,
    city            TEXT,
    country         TEXT,
    UNIQUE (name, city)
);

-- =============================================================================
-- Matches
-- =============================================================================

CREATE TABLE IF NOT EXISTS matches (
    match_id        TEXT PRIMARY KEY,   -- cricsheet match id
    match_type      TEXT NOT NULL,      -- Test / ODI / T20I / IPL / T20
    season          TEXT,               -- e.g. "2023/24" or "2024"
    date            DATE,
    venue_id        INT REFERENCES venues(venue_id),
    team1           TEXT NOT NULL,
    team2           TEXT NOT NULL,
    toss_winner     TEXT,
    toss_decision   TEXT,               -- bat / field
    winner          TEXT,               -- team name or "No result" or "Tied"
    win_by_runs     INT,
    win_by_wickets  INT,
    player_of_match TEXT,
    tournament      TEXT,               -- e.g. "IPL", "ICC Cricket World Cup"
    match_number    INT                 -- e.g. final, semifinal number
);

-- =============================================================================
-- Innings — one row per innings per match
-- =============================================================================

CREATE TABLE IF NOT EXISTS innings (
    innings_id      SERIAL PRIMARY KEY,
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    innings_number  INT NOT NULL,       -- 1, 2, 3, 4
    batting_team    TEXT NOT NULL,
    bowling_team    TEXT NOT NULL,
    total_runs      INT,
    total_wickets   INT,
    total_overs     NUMERIC(5, 1),
    extras          INT,
    UNIQUE (match_id, innings_number)
);

-- =============================================================================
-- Batting — one row per batter per innings
-- =============================================================================

CREATE TABLE IF NOT EXISTS batting (
    batting_id      SERIAL PRIMARY KEY,
    innings_id      INT NOT NULL REFERENCES innings(innings_id),
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    player_id       TEXT NOT NULL REFERENCES players(player_id),
    player_name     TEXT NOT NULL,      -- denormalized for fast queries
    team            TEXT NOT NULL,
    runs            INT NOT NULL DEFAULT 0,
    balls           INT NOT NULL DEFAULT 0,
    fours           INT NOT NULL DEFAULT 0,
    sixes           INT NOT NULL DEFAULT 0,
    strike_rate     NUMERIC(6, 2),
    dismissed       BOOLEAN DEFAULT FALSE,
    dismissal_kind  TEXT,               -- caught / bowled / lbw / run out etc.
    bowler          TEXT,               -- bowler who took the wicket
    fielder         TEXT,               -- fielder involved in dismissal
    batting_position INT,
    UNIQUE (innings_id, player_id)
);

-- =============================================================================
-- Bowling — one row per bowler per innings
-- =============================================================================

CREATE TABLE IF NOT EXISTS bowling (
    bowling_id      SERIAL PRIMARY KEY,
    innings_id      INT NOT NULL REFERENCES innings(innings_id),
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    player_id       TEXT NOT NULL REFERENCES players(player_id),
    player_name     TEXT NOT NULL,      -- denormalized for fast queries
    team            TEXT NOT NULL,
    overs           NUMERIC(4, 1),
    maidens         INT DEFAULT 0,
    runs_conceded   INT DEFAULT 0,
    wickets         INT DEFAULT 0,
    economy         NUMERIC(5, 2),
    wides           INT DEFAULT 0,
    no_balls        INT DEFAULT 0,
    UNIQUE (innings_id, player_id)
);

-- =============================================================================
-- Deliveries — ball by ball (optional, for detailed queries)
-- =============================================================================

CREATE TABLE IF NOT EXISTS deliveries (
    delivery_id     BIGSERIAL PRIMARY KEY,
    innings_id      INT NOT NULL REFERENCES innings(innings_id),
    match_id        TEXT NOT NULL REFERENCES matches(match_id),
    over_number     INT NOT NULL,
    ball_number     INT NOT NULL,
    batter          TEXT NOT NULL,
    bowler          TEXT NOT NULL,
    non_striker     TEXT,
    runs_batter     INT DEFAULT 0,
    runs_extras     INT DEFAULT 0,
    runs_total      INT DEFAULT 0,
    wicket          BOOLEAN DEFAULT FALSE,
    wicket_kind     TEXT,
    player_out      TEXT,
    UNIQUE (innings_id, over_number, ball_number)
);