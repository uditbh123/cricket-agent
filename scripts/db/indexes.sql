-- matches
CREATE INDEX IF NOT EXISTS idx_matches_type        ON matches(match_type);
CREATE INDEX IF NOT EXISTS idx_matches_season      ON matches(season);
CREATE INDEX IF NOT EXISTS idx_matches_date        ON matches(date);
CREATE INDEX IF NOT EXISTS idx_matches_tournament  ON matches(tournament);
CREATE INDEX IF NOT EXISTS idx_matches_winner      ON matches(winner);

-- innings
CREATE INDEX IF NOT EXISTS idx_innings_match       ON innings(match_id);
CREATE INDEX IF NOT EXISTS idx_innings_team        ON innings(batting_team);

-- batting
CREATE INDEX IF NOT EXISTS idx_batting_match       ON batting(match_id);
CREATE INDEX IF NOT EXISTS idx_batting_player      ON batting(player_id);
CREATE INDEX IF NOT EXISTS idx_batting_player_name ON batting(player_name);
CREATE INDEX IF NOT EXISTS idx_batting_team        ON batting(team);

-- bowling
CREATE INDEX IF NOT EXISTS idx_bowling_match       ON bowling(match_id);
CREATE INDEX IF NOT EXISTS idx_bowling_player      ON bowling(player_id);
CREATE INDEX IF NOT EXISTS idx_bowling_player_name ON bowling(player_name);
CREATE INDEX IF NOT EXISTS idx_bowling_team        ON bowling(team);

-- deliveries
CREATE INDEX IF NOT EXISTS idx_deliveries_innings  ON deliveries(innings_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_match    ON deliveries(match_id);
CREATE INDEX IF NOT EXISTS idx_deliveries_batter   ON deliveries(batter);
CREATE INDEX IF NOT EXISTS idx_deliveries_bowler   ON deliveries(bowler);

-- player fuzzy name search
CREATE INDEX IF NOT EXISTS idx_players_name_trgm
    ON players USING gin(name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_batting_name_trgm
    ON batting USING gin(player_name gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_bowling_name_trgm
    ON bowling USING gin(player_name gin_trgm_ops);