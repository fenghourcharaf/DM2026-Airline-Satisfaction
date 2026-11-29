"""Shared look and session helpers."""
import pandas as pd
import plotly.express as px
import plotly.io as pio
import streamlit as st

# colour-blind safe palette
COLORS = ["#6366F1", "#F59E0B", "#10B981", "#EC4899", "#38BDF8", "#F97316", "#94A3B8"]
px.defaults.color_discrete_sequence = COLORS

BASE_CSS = """
<style>
:root {
  --accent: #6366F1;
  --accent-2: #8B5CF6;
  --cyan: #22D3EE;
  --text: #172033;
  --muted: #64748B;
  --surface: rgba(255,255,255,.82);
  --surface-solid: #FFFFFF;
  --border: rgba(99,102,241,.14);
  --shadow: 0 16px 40px rgba(42,48,78,.10);
}
html, body, [class*="css"] { font-family: Inter, "Segoe UI", sans-serif; }
.stApp {
  background:
    radial-gradient(circle at 88% 8%, rgba(99,102,241,.10), transparent 24rem),
    radial-gradient(circle at 8% 35%, rgba(34,211,238,.07), transparent 20rem),
    #F6F8FC;
  color: var(--text);
}
.block-container { max-width: 1180px; padding-top: 2.25rem; padding-bottom: 4rem; }
[data-testid="stHeader"] { background: transparent; }
[data-testid="stToolbar"] { opacity: .35; }
[data-testid="stSidebar"] {
  background: rgba(255,255,255,.88);
  border-right: 1px solid var(--border);
  box-shadow: 8px 0 30px rgba(42,48,78,.04);
  backdrop-filter: blur(18px);
}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] { color: var(--text); }
[data-testid="stSidebarNav"] a {
  border-radius: 10px;
  margin: 2px 0;
  transition: background .2s ease, transform .2s ease, color .2s ease;
}
[data-testid="stSidebarNav"] a:hover { background: rgba(99,102,241,.09); transform: translateX(3px); }
[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: linear-gradient(90deg, rgba(99,102,241,.16), rgba(99,102,241,.05));
  color: var(--accent) !important;
  font-weight: 700;
}
.hero {
  position: relative;
  overflow: hidden;
  color: #fff;
  padding: 1.55rem 1.7rem;
  border-radius: 22px;
  margin: 0 0 1.35rem;
  background: linear-gradient(125deg, #312E81 0%, #6366F1 55%, #0891B2 100%);
  box-shadow: 0 18px 45px rgba(79,70,229,.22);
  animation: dm-rise .55s cubic-bezier(.2,.75,.25,1) both;
}
.hero::after {
  content:"";
  position:absolute;
  width:260px; height:260px;
  right:-95px; top:-175px;
  border-radius:50%;
  background:rgba(255,255,255,.13);
  box-shadow: 0 0 80px rgba(34,211,238,.18);
}
.hero h1 { color:#fff; margin:0; font-size:2rem; line-height:1.15; letter-spacing:-.035em; }
.hero p { color:rgba(255,255,255,.82); margin:.55rem 0 0; font-size:1rem; }
[data-testid="stVerticalBlockBorderWrapper"],
[data-testid="stContainer"]:has(> div > [data-testid="stMarkdownContainer"]),
[data-testid="stExpander"] {
  border: 1px solid var(--border) !important;
  border-radius: 16px !important;
  background: var(--surface) !important;
  box-shadow: 0 8px 24px rgba(42,48,78,.055);
  backdrop-filter: blur(12px);
}
[data-testid="stMetric"] {
  background: var(--surface-solid);
  border: 1px solid var(--border);
  border-radius: 16px;
  padding: 1rem 1.1rem;
  box-shadow: 0 8px 24px rgba(42,48,78,.055);
  transition: transform .22s ease, box-shadow .22s ease;
}
[data-testid="stMetric"]:hover { transform: translateY(-3px); box-shadow: var(--shadow); }
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--text); }
.stButton > button,
.stDownloadButton > button,
.stLinkButton > button {
  border: 1px solid var(--border);
  border-radius: 12px;
  min-height: 44px;
  font-weight: 700;
  box-shadow: 0 5px 14px rgba(42,48,78,.07);
  transition: transform .18s ease, box-shadow .18s ease, border-color .18s ease;
}
.stButton > button:hover,
.stDownloadButton > button:hover,
.stLinkButton > button:hover { transform: translateY(-2px); box-shadow: 0 10px 22px rgba(79,70,229,.16); }
button[kind="primary"] { background: linear-gradient(135deg,var(--accent),var(--accent-2)) !important; border:0 !important; }
[data-baseweb="tab"] { padding: .75rem 1rem; }
[data-baseweb="tab-list"] { border-bottom: 1px solid var(--border); gap:.35rem; }
[data-baseweb="tab"][aria-selected="true"] { color:var(--accent) !important; border-bottom-color:var(--accent) !important; }
[data-testid="stDataFrame"] { border:1px solid var(--border); border-radius:14px; overflow:hidden; }
[data-testid="stAlert"] { border-radius:14px; border:1px solid var(--border); }
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea {
  border-radius:10px;
  border-color:var(--border);
}
footer { visibility:hidden; }
#MainMenu { visibility:hidden; }
.dm-enter { animation: dm-rise .5s cubic-bezier(.2,.75,.25,1) both; }
.dm-delay-1 { animation-delay:.08s; }
.dm-delay-2 { animation-delay:.16s; }
@keyframes dm-rise { from { opacity:0; transform:translateY(12px); } to { opacity:1; transform:translateY(0); } }
@media (max-width: 700px) {
  .block-container { padding:1.25rem .75rem 3rem; }
  .hero { border-radius:17px; padding:1.25rem; }
  .hero h1 { font-size:1.55rem; }
}
@media (prefers-reduced-motion: reduce) { *, *::before, *::after { animation:none !important; transition:none !important; } }
</style>
"""

DARK_CSS = """
<style>
:root {
  --text:#EDF2FF; --muted:#A7B0C4; --surface:rgba(23,27,43,.86);
  --surface-solid:#171B2B; --border:rgba(165,180,252,.14); --shadow:0 18px 44px rgba(0,0,0,.28);
}
.stApp {
  background:
    radial-gradient(circle at 88% 8%, rgba(99,102,241,.18), transparent 24rem),
    radial-gradient(circle at 8% 35%, rgba(34,211,238,.09), transparent 20rem),
    #0E111C;
  color:var(--text);
}
[data-testid="stSidebar"] { background:rgba(14,17,28,.94); box-shadow:8px 0 30px rgba(0,0,0,.16); }
[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stContainer"]:has(> div > [data-testid="stMarkdownContainer"]), [data-testid="stExpander"] { background:var(--surface)!important; }
[data-testid="stMetric"] { background:var(--surface-solid); }
[data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color:var(--text); }
[data-baseweb="tab"] { color:var(--muted)!important; }
[data-testid="stDataFrame"] { background:#171B2B; }
[data-baseweb="input"], [data-baseweb="base-input"] { background:#171B2B!important; color:var(--text)!important; }
[data-baseweb="select"] > div, [data-baseweb="popover"] { background:#171B2B!important; }
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li, [data-testid="stCaptionContainer"] { color:var(--text); }
</style>
"""

pio.templates.default = "plotly_white"


def apply_theme():
    """Apply the selected in-app theme and corresponding chart palette."""
    dark = st.session_state.get("dark_mode", False)
    st.html(BASE_CSS)
    if dark:
        st.html(DARK_CSS)
        pio.templates.default = "plotly_dark"
    else:
        pio.templates.default = "plotly_white"


def header(title, subtitle):
    apply_theme()
    st.html(f'<div class="hero dm-enter"><h1>{title}</h1><p>{subtitle}</p></div>')


def set_data(df, name):
    st.session_state.update(raw=df, df=df, name=name, log=[])
    for key in ["results", "clusters", "rules"]:
        st.session_state.pop(key, None)


def require_data() -> pd.DataFrame:
    if "df" not in st.session_state:
        st.info("No dataset yet. Open **Data** in the sidebar to upload a file or load a demo.")
        st.stop()
    return st.session_state.df


def download(df, filename, label="Download CSV"):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), filename, "text/csv")
