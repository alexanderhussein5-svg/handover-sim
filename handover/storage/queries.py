"""Small read helpers; the dashboard (stage 2) imports only from here."""
import pandas as pd


def trial_ids(conn, source="sim"):
    return pd.read_sql_query("SELECT DISTINCT trial FROM samples WHERE source = ? ORDER BY trial",
                             conn, params=(source,))["trial"].tolist()


def trial_samples(conn, trial, source="sim"):
    return pd.read_sql_query("SELECT * FROM samples WHERE source = ? AND trial = ? ORDER BY t",
                             conn, params=(source, trial))


def latest_results(conn):
    """Most recent value for every (split, model, metric), whichever script wrote it."""
    return pd.read_sql_query(
        "SELECT r.* FROM results r JOIN (SELECT split, model, metric, MAX(run) AS run FROM results "
        "GROUP BY split, model, metric) m USING (split, model, metric, run) ORDER BY split, model, metric", conn)


def test_trials(conn, model="logreg"):
    return pd.read_sql_query("SELECT DISTINCT trial FROM predictions WHERE model = ? ORDER BY trial",
                             conn, params=(model,))["trial"].tolist()


def overview(conn, source="sim"):
    return pd.read_sql_query(
        "SELECT COUNT(DISTINCT trial) AS trials, COUNT(*) AS samples, "
        "SUM(CASE WHEN usable = 1 THEN 1 ELSE 0 END) AS usable, "
        "AVG(CASE WHEN usable = 1 THEN y END) AS positive_rate FROM samples WHERE source = ?",
        conn, params=(source,)).iloc[0].to_dict()


def meta(conn):
    return dict(conn.execute("SELECT key, value FROM meta").fetchall())
