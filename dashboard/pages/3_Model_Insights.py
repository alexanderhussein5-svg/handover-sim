import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
import common

st.set_page_config(page_title="Model insights", layout="wide")
st.title("Model insights")
st.caption("SIMULATED data.")
r = common.results()
common.need_data(r)

st.subheader("Scores: cross-validation (training trials) and held-out test")
sc = r[r["split"].isin(["cv", "test"]) & ~r["metric"].str.endswith("_std")]
st.dataframe(sc.pivot_table(index=["split", "model"], columns="metric", values="value").round(3))
st.caption("PR-AUC is the headline because positives are rare. Precision and recall are at a 0.5 cut-off.")

st.subheader("Feature ablation: PR-AUC lost when a feature is removed")
ab = r[r["split"] == "ablation"].copy()
if ab.empty:
    st.info("Run python scripts/evaluate.py to produce the ablation.")
else:
    ab["feature"] = ab["metric"].str.replace("removed:", "", regex=False)
    cols = st.columns(2)
    for col, model in zip(cols, ["logreg", "tree"]):
        a = ab[ab["model"] == model].set_index("feature")["value"]
        delta = (a.drop("(none)") - a["(none)"]).sort_values()
        with col:
            st.markdown(f"**{model}** (full model PR-AUC {a['(none)']:.3f})")
            st.bar_chart(delta)
    st.caption("Several optical features carry the same information, so removing one rarely hurts much. "
               "Read the ranking, not the size.")

st.subheader("Logistic regression weights (standardised features)")
co = r[(r["split"] == "coef")].set_index("metric")["value"].sort_values()
st.bar_chart(co)
st.caption("Do not read single weights as importance: correlated features share the credit and the signs can flip. "
           "These are the numbers that will be copied onto the ESP32 later.")
