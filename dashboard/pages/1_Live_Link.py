import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import common
from handover import config as C
from handover.strategies import make_strategy
from handover.evaluation.compare import run_strategy
from handover.evaluation.metrics import trial_counts, failure_events
from handover.evaluation.switching import link_timeline

st.set_page_config(page_title="Live link", layout="wide")
st.title("Live link")
st.caption("SIMULATED trial from the held-out test set. Change the strategy and its settings on the left.")

trials = common.test_trials()
common.need_data(trials)
tid = st.sidebar.selectbox("Test trial", trials, index=0)
name = st.sidebar.radio("Strategy", ["A_loss", "B_event", "C_ml"],
                        format_func={"A_loss": "A: loss-triggered", "B_event": "B: event-triggered",
                                     "C_ml": "C: ML predictor"}.get)
model = "logreg"
params = {}
if name == "A_loss":
    params = {"hold": st.sidebar.slider("Samples below limit before switching", 1, 10, C.LOSS_HOLD),
              "back_level": st.sidebar.slider("Level that counts as recovered", 0.25, 0.8, C.BACK_LEVEL, 0.05),
              "back_hold": st.sidebar.slider("Samples recovered before returning", 1, 30, C.BACK_HOLD)}
elif name == "B_event":
    params = {"t1": st.sidebar.slider("Optical threshold T1", 0.25, 0.8, C.EV_T1, 0.05),
              "hys": st.sidebar.slider("Hysteresis", 0.0, 0.2, C.EV_HYS, 0.01),
              "ttt": st.sidebar.slider("Time-to-trigger (samples)", 1, 10, C.EV_TTT),
              "ttt_back": st.sidebar.slider("Time-to-return (samples)", 1, 30, C.EV_TTT_BACK)}
else:
    model = st.sidebar.selectbox("Model", ["logreg", "tree", "boosting"])
    p_def = common.system_table().loc[f"C_ml_{model}", "p_on"] if f"C_ml_{model}" in common.system_table().index else 0.5
    params = {"p_on": st.sidebar.slider("Alarm probability threshold", 0.05, 0.99, float(round(p_def, 2)), 0.01),
              "back_hold": st.sidebar.slider("Samples recovered before returning", 1, 30, C.BACK_HOLD)}

df = common.trial(tid)
pred = common.predictions(model, tid)
prob = pred["prob"].to_numpy() if name == "C_ml" and len(pred) == len(df) else None
tr = {"opt": df["opt"].to_numpy(), "wifi": df["wifi"].to_numpy(), "prob": prob}
want = run_strategy(make_strategy(name, **params), tr)
link, decisions = link_timeline(want)
cnt = trial_counts(df["true_opt"].to_numpy(), want)
time_s = df["t"].to_numpy() * C.DT

fig, ax = plt.subplots(3 if prob is not None else 2, 1, figsize=(11, 7 if prob is not None else 5.5), sharex=True)
a = ax[0]
a.plot(time_s, df["opt"], lw=0.8, label="measured optical level")
a.plot(time_s, df["true_opt"], "k--", lw=0.8, label="true level")
a.axhline(C.THR, color="red", lw=1, ls=":", label=f"usable limit ({C.THR})")
for s, e in failure_events(df["true_opt"].to_numpy()):
    a.axvspan(s * C.DT, e * C.DT, color="red", alpha=0.12)
for lv, col, lab in ((1, "tab:blue", "on Wi-Fi"), (2, "tab:orange", "switching")):
    m = link == lv
    a.fill_between(time_s, 0, 1, where=m, transform=a.get_xaxis_transform(), color=col, alpha=0.18, label=lab)
a.set_ylabel("optical level"); a.legend(loc="upper right", ncol=5, fontsize=7)
ax[1].plot(time_s, df["wifi"], color="tab:green", lw=0.8, label="measured")
ax[1].plot(time_s, df["wifi_true"], "k--", lw=0.6, label="true")
ax[1].axhline(C.WIFI_MIN, color="red", ls=":", lw=1, label=f"unusable below {C.WIFI_MIN:.0f} dBm")
ax[1].legend(loc="lower right", fontsize=7, ncol=3); ax[1].set_ylabel("Wi-Fi RSSI (dBm)")
if prob is not None:
    ax[2].plot(time_s, prob, color="purple", lw=0.8)
    ax[2].axhline(params["p_on"], color="purple", ls=":", lw=1)
    ax[2].set_ylabel("failure probability"); ax[2].set_ylim(0, 1)
ax[-1].set_xlabel("time (s)")
fig.tight_layout()
st.pyplot(fig)

c = st.columns(6)
c[0].metric("Failures", cnt["failures"])
c[1].metric("Warned early", cnt["early"])
c[2].metric("Late / missed", f"{cnt['late']} / {cnt['missed']}")
c[3].metric("False alarms", cnt["false_alarms"])
c[4].metric("Ping-pong", cnt["ping_pong"])
c[5].metric("Outage (s)", f"{cnt['outage_samples'] * C.DT:.1f}")
if name == "C_ml" and prob is None:
    st.info("No stored probabilities for this trial/model. Run python scripts/evaluate.py.")
st.subheader("Switch log")
st.dataframe(pd.DataFrame([{"time (s)": round(d * C.DT, 1), "action": "to Wi-Fi" if t else "back to optical"}
                           for d, t in decisions]), hide_index=True)
