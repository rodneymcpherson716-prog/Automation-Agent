-- Schema restored from the bundled Automation Agent relational database.

CREATE TABLE IF NOT EXISTS courses (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS holes (
    id INTEGER PRIMARY KEY,
    course_id INTEGER NOT NULL REFERENCES courses(id),
    hole_number INTEGER NOT NULL CHECK (hole_number BETWEEN 1 AND 18),
    par INTEGER CHECK (par BETWEEN 3 AND 6),
    distance_yards INTEGER CHECK (distance_yards > 0),
    UNIQUE (course_id, hole_number)
);

CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    session_uuid TEXT NOT NULL UNIQUE,
    started_at DATETIME,
    ended_at DATETIME,
    version TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS clubs (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL COLLATE NOCASE UNIQUE CHECK (length(trim(name)) > 0),
    category TEXT,
    max_distance REAL CHECK (max_distance > 0),
    max_distance_unit TEXT CHECK (max_distance_unit IN ('yd', 'ft')),
    CHECK ((max_distance IS NULL) = (max_distance_unit IS NULL))
);

CREATE TABLE IF NOT EXISTS club_distances (
    id INTEGER PRIMARY KEY,
    club_id INTEGER NOT NULL REFERENCES clubs(id),
    distance_unit TEXT NOT NULL CHECK (distance_unit IN ('yd', 'ft')),
    average_distance REAL CHECK (average_distance >= 0),
    sample_size INTEGER NOT NULL DEFAULT 0 CHECK (sample_size >= 0),
    last_updated DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (club_id, distance_unit)
);

CREATE TABLE IF NOT EXISTS wind_conditions (
    id INTEGER PRIMARY KEY,
    speed REAL CHECK (speed >= 0),
    low_mph REAL CHECK (low_mph >= 0),
    high_mph REAL CHECK (high_mph >= 0 AND (low_mph IS NULL OR high_mph >= low_mph)),
    direction TEXT,
    direction_reference TEXT CHECK (direction_reference IN ('screen', 'course')),
    screen_dx REAL CHECK (screen_dx BETWEEN -1 AND 1),
    screen_dy REAL CHECK (screen_dy BETWEEN -1 AND 1),
    raw_text TEXT,
    captured_at DATETIME,
    CHECK ((direction IS NULL) = (direction_reference IS NULL))
);

CREATE TABLE IF NOT EXISTS shots (
    id INTEGER PRIMARY KEY,
    source_shot_id TEXT UNIQUE,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    hole_id INTEGER REFERENCES holes(id),
    club_id INTEGER REFERENCES clubs(id),
    wind_id INTEGER REFERENCES wind_conditions(id),
    hole_number INTEGER CHECK (hole_number BETWEEN 1 AND 18),
    par INTEGER CHECK (par BETWEEN 3 AND 6),
    stroke INTEGER CHECK (stroke > 0),
    mode TEXT,
    target_distance REAL CHECK (target_distance > 0),
    target_unit TEXT CHECK (target_unit IN ('yd', 'ft')),
    elevation_change REAL, -- feet
    lie TEXT,
    lie_low_percent REAL CHECK (lie_low_percent BETWEEN 0 AND 100),
    lie_high_percent REAL CHECK (lie_high_percent BETWEEN 0 AND 100 AND (lie_low_percent IS NULL OR lie_high_percent >= lie_low_percent)),
    club_range REAL CHECK (club_range > 0),
    club_range_unit TEXT CHECK (club_range_unit IN ('yd', 'ft')),
    requested_power_percent REAL CHECK (requested_power_percent BETWEEN 0 AND 100),
    power_percent REAL CHECK (power_percent BETWEEN 0 AND 100),
    spin_type TEXT,
    aimed_offset REAL,
    recommended BOOLEAN NOT NULL DEFAULT 0 CHECK (recommended IN (0, 1)),
    captured_at DATETIME,
    artifact TEXT,
    capture_json TEXT,
    CHECK ((target_distance IS NULL) = (target_unit IS NULL)),
    CHECK ((club_range IS NULL) = (club_range_unit IS NULL))
);

CREATE TABLE IF NOT EXISTS shot_results (
    id INTEGER PRIMARY KEY,
    shot_id INTEGER NOT NULL UNIQUE REFERENCES shots(id) ON DELETE CASCADE,
    outcome TEXT CHECK (outcome IN ('next', 'complete')),
    landing_surface TEXT CHECK (landing_surface IN (
        'FAIRWAY', 'ROUGH', 'HEAVY ROUGH', 'GREEN', 'FRINGE', 'BUNKER', 'WATER', 'OUT_OF_BOUNDS', 'DIRT', 'TEE'
    )),
    final_lie TEXT,
    final_distance_to_pin REAL CHECK (final_distance_to_pin >= 0),
    final_distance_unit TEXT CHECK (final_distance_unit IN ('yd', 'ft')),
    carry_distance REAL CHECK (carry_distance >= 0), -- yards
    rollout_distance REAL CHECK (rollout_distance >= 0), -- yards
    result_rating TEXT,
    captured_at DATETIME,
    CHECK ((final_distance_to_pin IS NULL) = (final_distance_unit IS NULL))
);

CREATE TABLE IF NOT EXISTS recommendations (
    id INTEGER PRIMARY KEY,
    shot_id INTEGER NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
    recommended_club TEXT NOT NULL,
    recommended_power REAL CHECK (recommended_power BETWEEN 0 AND 100), -- percent
    recommended_spin TEXT,
    confidence REAL CHECK (confidence BETWEEN 0 AND 1),
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS agent_events (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    event_type TEXT NOT NULL,
    event_message TEXT,
    severity TEXT NOT NULL DEFAULT 'INFO' CHECK (severity IN ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL')),
    created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS screenshots (
    id INTEGER PRIMARY KEY,
    shot_id INTEGER NOT NULL REFERENCES shots(id) ON DELETE CASCADE,
    image_path TEXT NOT NULL,
    image_type TEXT NOT NULL CHECK (image_type IN ('HOLE', 'WIND', 'CLUB', 'BEFORE_SHOT', 'SWING_METER', 'RESULT')),
    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (shot_id, image_type, image_path)
);

CREATE TABLE IF NOT EXISTS user_stats (
    id INTEGER PRIMARY KEY,
    username TEXT NOT NULL COLLATE NOCASE,
    session_id INTEGER REFERENCES sessions(id),
    fairways_hit INTEGER CHECK (fairways_hit >= 0),
    fairways_attempted INTEGER CHECK (fairways_attempted >= 0),
    greens_in_regulation INTEGER CHECK (greens_in_regulation >= 0),
    gir_opportunities INTEGER CHECK (gir_opportunities >= 0),
    accuracy_percent REAL CHECK (accuracy_percent BETWEEN 0 AND 100),
    perfect_hits INTEGER CHECK (perfect_hits >= 0),
    tracked_shots INTEGER CHECK (tracked_shots >= 0),
    captured_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    CHECK (fairways_hit <= fairways_attempted),
    CHECK (greens_in_regulation <= gir_opportunities),
    CHECK (perfect_hits <= tracked_shots)
);

CREATE INDEX IF NOT EXISTS ix_shots_session_hole ON shots (session_id, hole_number, stroke);

CREATE INDEX IF NOT EXISTS ix_shots_club ON shots (club_id);

CREATE INDEX IF NOT EXISTS ix_shots_hole ON shots (hole_id);

CREATE INDEX IF NOT EXISTS ix_shots_wind ON shots (wind_id);

CREATE INDEX IF NOT EXISTS ix_shots_target ON shots (target_unit, target_distance);

CREATE INDEX IF NOT EXISTS ix_recommendations_shot ON recommendations (shot_id);

CREATE INDEX IF NOT EXISTS ix_recommendations_confidence ON recommendations (confidence);

CREATE INDEX IF NOT EXISTS ix_agent_events_session_time ON agent_events (session_id, created_at);

CREATE INDEX IF NOT EXISTS ix_user_stats_session ON user_stats (session_id);

CREATE INDEX IF NOT EXISTS ix_user_stats_history ON user_stats (username, captured_at);
