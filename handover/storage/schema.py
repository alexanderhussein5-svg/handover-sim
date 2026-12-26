"""Database layout. 'source' separates simulated rows from real testbed rows (added later)."""

SAMPLES = """
CREATE TABLE IF NOT EXISTS samples (
    source    TEXT    NOT NULL,          -- 'sim' or 'real'
    trial     INTEGER NOT NULL,
    t         INTEGER NOT NULL,          -- sample index within the trial
    opt       REAL, amb REAL, wifi REAL, -- what the receiver observes
    opt_mean  REAL, opt_std REAL, opt_min REAL, opt_max REAL,
    opt_slope REAL, sar REAL, wifi_mean REAL,
    true_opt  REAL, wifi_true REAL, r REAL, blocked INTEGER,   -- simulator truth (NULL for real data); never features
    y         INTEGER, usable INTEGER,
    PRIMARY KEY (source, trial, t)
)"""

RESULTS = """
CREATE TABLE IF NOT EXISTS results (
    run   TEXT NOT NULL,                 -- e.g. a timestamp
    split TEXT NOT NULL,                 -- 'cv' or 'test'
    model TEXT NOT NULL,
    metric TEXT NOT NULL,
    value REAL,
    PRIMARY KEY (run, split, model, metric)
)"""

CURVES = """
CREATE TABLE IF NOT EXISTS curves (
    model TEXT NOT NULL, split TEXT NOT NULL, threshold REAL NOT NULL,
    failures INTEGER, early_rate REAL, carried_rate REAL, late_rate REAL, missed_rate REAL, lead_time_s REAL,
    false_alarms_per_hour REAL, switches_per_hour REAL, ping_pong_per_hour REAL,
    outage_s_per_hour REAL, time_on_wifi_frac REAL,
    PRIMARY KEY (model, split, threshold)
)"""

PREDICTIONS = """
CREATE TABLE IF NOT EXISTS predictions (       -- model failure probability on the held-out test trials
    model TEXT NOT NULL, trial INTEGER NOT NULL, t INTEGER NOT NULL, prob REAL,
    PRIMARY KEY (model, trial, t)
)"""

META = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT)"""

ALL = [SAMPLES, RESULTS, CURVES, PREDICTIONS, META]
