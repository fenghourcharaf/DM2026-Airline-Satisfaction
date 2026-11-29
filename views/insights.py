import json
from pathlib import Path

import pandas as pd
import streamlit as st

from dm import ui

R = Path(__file__).resolve().parents[1] / "reports"
ui.header("✈️ Airline passenger satisfaction", "Results of the full study. Rebuild them with: python run_analysis.py")
if not (R / "summary.json").exists():
    st.info("Run `python run_analysis.py` first.")
    st.stop()
facts = json.loads((R / "summary.json").read_text(encoding="utf-8"))


def table(name):
    st.dataframe(pd.read_csv(R / "tables" / f"{name}.csv").round(3), hide_index=True)


def figure(name):
    st.image(str(R / "figures" / f"{name}.png"))


final = facts["final"]
st.caption(f"Tuned {facts['best_model']}, scored on {facts['test_rows']:,} unseen passengers")
for col, key in zip(st.columns(4), ["Accuracy", "F1", "Recall", "ROC AUC"]):
    col.metric(key, f"{final[key]:.3f}")
t1, t2, t3, t4 = st.tabs(["Who is satisfied?", "Models", "Passenger groups", "Rules"])
with t1:
    figure("segments")
    figure("ratings")
    figure("importance")
with t2:
    table("test_results")
    st.caption("SVM trained on 8,000 rows, k-NN on 30,000.")
    a, b = st.columns(2)
    with a:
        figure("confusion")
        figure("roc")
    with b:
        figure("learning_curve")
        figure("pr")
with t3:
    st.write("The groups overlap (low silhouette): read them as tendencies.")
    table("cluster_profiles")
    figure("clusters")
    table("clustering")
with t4:
    st.subheader("Leading to satisfaction")
    table("rules_satisfied")
    st.subheader("Leading to dissatisfaction")
    table("rules_dissatisfied")
if (R / "report.html").exists():
    st.download_button("Download the full report", (R / "report.html").read_bytes(),
                       "airline_report.html", "text/html", type="primary")
