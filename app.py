"""Data Mining Studio. Run with:  streamlit run app.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import streamlit as st
from dm import ui

st.set_page_config(page_title="Data Mining Studio", page_icon="⛏️", layout="wide", initial_sidebar_state="expanded")

if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

ui.apply_theme()


def page(file, title, icon, **kw):
    return st.Page(f"views/{file}.py", title=title, icon=f":material/{icon}:", **kw)


nav = st.navigation({
    "Start": [page("home", "Home", "home", default=True), page("load", "Data", "upload_file"),
              page("insights", "Airline results", "flight")],
    "Prepare": [page("clean", "Cleaning", "cleaning_services"), page("explore", "Exploration", "monitoring"),
                page("preprocess", "Preprocessing", "tune")],
    "Mine": [page("classify", "Classification", "category"), page("cluster", "Clustering", "bubble_chart"),
             page("rules", "Association rules", "hub")],
    "Share": [page("report", "Report", "description")],
})

with st.sidebar:
    st.markdown("### Appearance")
    dark = st.toggle("🌙 Dark mode", key="dark_mode")
    if dark:
        ui.apply_theme()

if "df" in st.session_state:
    st.sidebar.markdown("---")
    st.sidebar.success(f"**{st.session_state['name']}**\n\n{len(st.session_state.df):,} rows × {st.session_state.df.shape[1]} columns")

nav.run()
