import streamlit as st

from dm import ui

ui.header("Data Mining Studio", "Turn raw data into clear, defensible decisions.")

st.markdown('<div class="dm-enter dm-delay-1" style="margin:.15rem 0 1rem;color:var(--muted);font-weight:700;letter-spacing:.08em;text-transform:uppercase;font-size:.76rem">Your workflow</div>', unsafe_allow_html=True)

steps = [
    ("1", "Collect", "Upload CSV or Excel, or explore a built-in demo dataset.", "upload_file"),
    ("2", "Prepare", "Clean, impute, encode and scale while preventing leakage.", "tune"),
    ("3", "Explore", "Understand distributions, outliers and relationships.", "monitoring"),
    ("4", "Mine", "Build classifiers, clusters and association rules.", "hub"),
    ("5", "Evaluate", "Compare metrics, curves, folds and search results.", "analytics"),
    ("6", "Share", "Present findings and export a polished report.", "description"),
]

for row_index in range(2):
    cols = st.columns(3)
    for col, (number, title, text, icon) in zip(cols, steps[row_index * 3:(row_index + 1) * 3]):
        with col:
            with st.container(border=True):
                st.markdown(f'<div class="dm-enter dm-delay-{row_index + 1}" style="display:flex;align-items:center;justify-content:space-between;margin-bottom:.35rem"><span style="display:grid;place-items:center;width:38px;height:38px;border-radius:12px;background:linear-gradient(135deg,#6366F1,#8B5CF6);color:white;font-weight:800">{number}</span><span style="color:#6366F1;font-size:1.35rem">•</span></div>', unsafe_allow_html=True)
                st.subheader(title)
                st.write(text)

st.markdown("<div style='height:.35rem'></div>", unsafe_allow_html=True)
cta_left, cta_right = st.columns(2)
with cta_left:
    st.page_link("views/load.py", label="Load your first dataset", icon=":material/upload_file:", use_container_width=True)
with cta_right:
    st.page_link("views/insights.py", label="Explore the airline study", icon=":material/flight:", use_container_width=True)
