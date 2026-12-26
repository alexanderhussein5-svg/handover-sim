"""Start with:  streamlit run dashboard/app.py   (from the project root)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import streamlit as st
import common

st.set_page_config(page_title="Predictive link switching", layout="wide")
meta = common.meta()
st.title("Predictive link switching: hybrid optical / Wi-Fi")
st.caption(f"Simulator preset: {meta.get('sim_preset', 'unknown')}. SIMULATED DATA. Every number here comes from the simulator, not from hardware. "
           "Simulated and measured results are kept separate.")

ov = common.overview()
common.need_data([ov] if ov and ov.get("samples") else [])
c = st.columns(4)
c[0].metric("Trials", int(ov["trials"]))
c[1].metric("Samples", f"{int(ov['samples']):,}")
c[2].metric("Usable rows", f"{int(ov['usable']):,}")
c[3].metric("Positive rate", f"{ov['positive_rate']:.1%}")

st.subheader("Strategy comparison on held-out trials")
sys_tbl = common.system_table()
common.need_data(sys_tbl)
show = sys_tbl[["early_rate", "late_rate", "missed_rate", "false_alarms_per_hour", "ping_pong_per_hour",
                "outage_s_per_hour", "switches_per_hour"]].round(3)
st.dataframe(show)
st.markdown("Pages on the left: **Live link** (watch one trial and change the strategy settings), "
            "**Strategy comparison** (operating curves), **Model insights** (scores, ablation, weights).")
