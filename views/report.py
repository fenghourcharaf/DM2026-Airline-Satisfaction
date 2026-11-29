from datetime import date
from html import escape

import streamlit as st

from dm import ui

ui.header("Knowledge representation", "Gather your results into one report.")
df = ui.require_data()


def table(frame):
    return frame.to_html(index=False, border=0, float_format="%.3f")


notes = st.text_area("Your interpretation (what did you learn, what are the limits?)", height=160)

parts = [f"<h1>Data mining report</h1><p>{date.today():%d %B %Y} · {escape(st.session_state['name'])}</p>",
         f"<h2>Data</h2><p>{len(df)} rows, {df.shape[1]} columns.</p>"]
if st.session_state.get("log"):
    parts.append("<h2>Cleaning</h2><ul>" + "".join(f"<li>{escape(l)}</li>" for l in st.session_state.log) + "</ul>")
parts.append("<h2>Descriptive statistics</h2>" + df.describe().to_html(border=0, float_format="%.2f")
             if not df.select_dtypes("number").empty else "")
if r := st.session_state.get("results"):
    parts.append(f"<h2>Classification of {escape(r['target'])}</h2><p>Features: {escape(', '.join(r['features']))}. "
                 f"Imbalance handling: {r['balancing']}.</p>" + table(r["table"]))
if c := st.session_state.get("clusters"):
    metrics = "".join(f"<li>{k}: {v:.3f}</li>" for k, v in c["metrics"].items())
    parts.append(f"<h2>Clustering with {c['name']}</h2><ul>{metrics}</ul>")
if (rules := st.session_state.get("rules")) is not None and not rules.empty:
    parts.append("<h2>Top association rules</h2>" + table(rules.head(10)))
if notes:
    parts.append(f"<h2>Interpretation</h2><p>{escape(notes).replace(chr(10), '<br>')}</p>")
style = ("<style>body{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;padding:0 16px;color:#1E1B3A}"
         "h1,h2{color:#312E81}table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ddd;padding:6px;text-align:right}</style>")
html = f"<!doctype html><meta charset='utf-8'>{style}{''.join(parts)}"
st.download_button("Download HTML report", html, "report.html", "text/html", type="primary")
st.caption("Open it in a browser and print to PDF if needed.")
st.html("".join(parts))
