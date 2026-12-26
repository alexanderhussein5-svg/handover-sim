"""Shared dashboard helpers. The dashboard only READS the database; it never trains or simulates."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import pandas as pd
import streamlit as st
from handover.storage import db, queries


def _read(fn, *args):
    conn = db.connect()                     # one short-lived connection per read (SQLite and Streamlit threads)
    try:
        return fn(conn, *args)
    finally:
        conn.close()


@st.cache_data(ttl=30)
def overview():
    return _read(queries.overview)


@st.cache_data(ttl=30)
def meta():
    return _read(queries.meta)


@st.cache_data(ttl=30)
def results():
    return _read(queries.latest_results)


@st.cache_data(ttl=30)
def test_trials():
    return _read(queries.test_trials)


@st.cache_data(ttl=30)
def trial(trial_id):
    return _read(queries.trial_samples, trial_id)


@st.cache_data(ttl=30)
def predictions(model, trial_id):
    return _read(lambda c, m, t: db.read_predictions(c, m, t), model, trial_id)


@st.cache_data(ttl=30)
def curve(model, split="test"):
    return _read(lambda c, m, s: db.read_curve(c, m, s), model, split)


def need_data(df_or_list):
    if df_or_list is None or len(df_or_list) == 0:
        st.warning("No results yet. In a terminal, from the project root, run:\n\n"
                   "`python scripts/generate_data.py`, then `python scripts/train_models.py`, "
                   "then `python scripts/evaluate.py`.")
        st.stop()


def system_table():
    r = results()
    s = r[r["split"] == "system"].pivot(index="model", columns="metric", values="value")
    return s
