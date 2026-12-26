import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
import streamlit as st
import common

st.set_page_config(page_title="Strategy comparison", layout="wide")
st.title("Strategy comparison")
st.caption("SIMULATED. Held-out test trials. Every strategy's main settings were tuned on TRAINING trials "
           "for the lowest outage, so the comparison is fair.")
t = common.system_table()
common.need_data(t)
labels = {"A_loss": "A loss", "B_event": "B event", "C_ml_logreg": "C logreg", "C_ml_tree": "C tree", "C_ml_boosting": "C boosting"}
t = t.rename(index=labels)
cols = ["early_rate", "carried_rate", "late_rate", "missed_rate", "false_alarms_per_hour", "ping_pong_per_hour",
        "outage_s_per_hour", "switches_per_hour", "lead_time_s", "p_on"]
st.dataframe(t[[c for c in cols if c in t.columns]].round(3))

c1, c2 = st.columns(2)
for col, container, title in ((c1, "outage_s_per_hour", "Outage (seconds per hour)"), (c2, "false_alarms_per_hour", "False alarms per hour")):
    with col:
        st.subheader(title)
        st.bar_chart(t[container])
c3, c4 = st.columns(2)
with c3:
    st.subheader("Share of failures: warned early / still on Wi-Fi / late / missed")
    st.bar_chart(t[["early_rate", "carried_rate", "late_rate", "missed_rate"]])
with c4:
    st.subheader("Ping-pong per hour")
    st.bar_chart(t["ping_pong_per_hour"])

st.subheader("ML operating curve (test trials)")
model = st.selectbox("Model", ["logreg", "tree", "boosting"])
cv = common.curve(model)
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
for k, (y, lab) in enumerate((("early_rate", "share of failures warned early"), ("outage_s_per_hour", "outage (s/hour)"))):
    ax[k].plot(cv["false_alarms_per_hour"], cv[y], "o-", label=f"ML ({model}), threshold sweep")
    for key, mark in (("A_loss", "s"), ("B_event", "^")):
        ax[k].plot(t.loc[labels[key], "false_alarms_per_hour"], t.loc[labels[key], y], mark, ms=9, label=labels[key])
    ax[k].set_xlabel("false alarms per hour"); ax[k].set_ylabel(lab); ax[k].grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.tight_layout()
st.pyplot(fig)
st.caption("Each point on the line is one alarm threshold. Moving along the line trades false alarms for earlier warnings.")
