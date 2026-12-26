import sqlite3
import pandas as pd
from handover.config import DB_PATH, DATA_DIR
from handover.storage import schema

SAMPLE_COLS = ["source", "trial", "t", "opt", "amb", "wifi", "opt_mean", "opt_std", "opt_min",
               "opt_max", "opt_slope", "sar", "wifi_mean", "true_opt", "wifi_true", "r", "blocked", "y", "usable"]


def connect(path=DB_PATH):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    cols = [r[1] for r in conn.execute("PRAGMA table_info(samples)")]
    if cols and "wifi_true" not in cols:                 # database from an older version: simulated data is regenerated anyway
        conn.execute("DROP TABLE samples")
    for stmt in schema.ALL:
        conn.execute(stmt)
    conn.commit()
    return conn


def write_samples(conn, df, source):
    """Replace all rows of this source (so re-running a script never duplicates data)."""
    out = df.copy()
    out["source"] = source
    conn.execute("DELETE FROM samples WHERE source = ?", (source,))
    out[SAMPLE_COLS].to_sql("samples", conn, if_exists="append", index=False, chunksize=5000)
    conn.commit()


def read_samples(conn, source="sim"):
    return pd.read_sql_query("SELECT * FROM samples WHERE source = ? ORDER BY trial, t", conn, params=(source,))


def write_results(conn, run, rows):
    """rows: iterable of dicts with split, model, metric, value."""
    conn.executemany(
        "INSERT OR REPLACE INTO results (run, split, model, metric, value) VALUES (?, ?, ?, ?, ?)",
        [(run, r["split"], r["model"], r["metric"], r["value"]) for r in rows])
    conn.commit()


def read_results(conn):
    return pd.read_sql_query("SELECT * FROM results ORDER BY run, split, model, metric", conn)


CURVE_COLS = ["model", "split", "threshold", "failures", "early_rate", "carried_rate", "late_rate", "missed_rate", "lead_time_s",
              "false_alarms_per_hour", "switches_per_hour", "ping_pong_per_hour", "outage_s_per_hour",
              "time_on_wifi_frac"]


def write_curve(conn, model, split, curve_df):
    conn.execute("DELETE FROM curves WHERE model = ? AND split = ?", (model, split))
    out = curve_df.copy()
    out["model"], out["split"] = model, split
    out[CURVE_COLS].to_sql("curves", conn, if_exists="append", index=False)
    conn.commit()


def read_curve(conn, model, split="test"):
    return pd.read_sql_query("SELECT * FROM curves WHERE model = ? AND split = ? ORDER BY threshold",
                             conn, params=(model, split))


def write_predictions(conn, model, trials):
    """trials: list of dicts with 'trial' and 'prob' (array)."""
    conn.execute("DELETE FROM predictions WHERE model = ?", (model,))
    rows = [(model, t["trial"], i, float(p)) for t in trials for i, p in enumerate(t["prob"])]
    conn.executemany("INSERT INTO predictions (model, trial, t, prob) VALUES (?, ?, ?, ?)", rows)
    conn.commit()


def read_predictions(conn, model, trial):
    return pd.read_sql_query("SELECT t, prob FROM predictions WHERE model = ? AND trial = ? ORDER BY t",
                             conn, params=(model, trial))


def set_meta(conn, key, value):
    conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
    conn.commit()
