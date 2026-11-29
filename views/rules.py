import pandas as pd
import plotly.express as px
import streamlit as st

from dm import airline, association, data, ui

ui.header("Association rules", "Discover what occurs together, with Apriori and FP-Growth.")
source = st.radio("Source", ["Bookstore demo", "Upload transactions", "Current dataset"], horizontal=True)
transactions = None
if source == "Bookstore demo":
    transactions = data.demo_transactions()
elif source == "Upload transactions":
    file = st.file_uploader("One transaction per line, items separated by commas", type=["csv", "txt"])
    if file:
        lines = file.getvalue().decode("utf-8-sig", errors="replace").splitlines()
        transactions = [[i.strip() for i in line.split(",") if i.strip()] for line in lines if line.strip()]
else:
    df = ui.require_data()
    df = df.sample(min(len(df), 10000), random_state=42)
    if airline.is_airline(df) and st.toggle("Airline baskets (low / medium / high ratings)", True):
        transactions = airline.to_transactions(df)
        cols = []
    else:
        cols = st.multiselect("Columns", df.columns, default=[c for c in df.columns if df[c].nunique() <= 10][:8])
    if cols:
        transactions = association.from_table(df[cols])
if not transactions:
    st.stop()

matrix = association.encode(transactions)
st.caption(f"{matrix.shape[0]} transactions, {matrix.shape[1]} distinct items")
a, b, c = st.columns(3)
algorithm = a.selectbox("Algorithm", list(association.ALGORITHMS))
support = b.slider("Minimum support", 0.01, 1.0, 0.2, 0.01)
confidence = c.slider("Minimum confidence", 0.1, 1.0, 0.5, 0.05)
if matrix.shape[1] > 200 and support < 0.05:
    st.error("Too many items for such a low support. Raise the minimum support.")
    st.stop()

itemsets, rules, seconds = association.mine(matrix, algorithm, support, confidence)
st.caption(f"Itemsets of up to 4 items, found in {seconds * 1000:.1f} ms")
t1, t2, t3 = st.tabs(["Rules", "Frequent itemsets", "Benchmark"])
with t1:
    if rules.empty:
        st.info("No rule found. Lower the support or the confidence.")
    else:
        table = association.readable(rules)
        min_lift = st.number_input("Minimum lift", 0.0, value=1.0, step=0.1)
        table = table[table["lift"] >= min_lift]
        st.session_state.rules = table
        st.dataframe(table.round(3), hide_index=True)
        if not table.empty:
            st.plotly_chart(px.scatter(table, x="support", y="confidence", color="lift", size="lift",
                                       hover_data=["antecedents", "consequents"], color_continuous_scale="Viridis"))
            top = table.iloc[0]
            st.success(f"Strongest rule: **{{{top.antecedents}}} → {{{top.consequents}}}**. "
                       f"It holds in {top.confidence:.0%} of cases, {top.lift:.2f} times the baseline.")
            ui.download(table, "rules.csv", "Download rules")
        st.caption("Lift > 1: positive association. Lift = 1: independence. Lift < 1: negative association.")
with t2:
    if not itemsets.empty:
        st.dataframe(itemsets.assign(itemsets=itemsets["itemsets"].map(lambda s: ", ".join(sorted(map(str, s))))),
                     hide_index=True)
with t3:
    st.write("Compare both algorithms on 5000 synthetic transactions with 50 items.")
    if st.button("Run benchmark"):
        with st.spinner("Measuring..."):
            result = association.benchmark(association.encode(data.random_transactions()))
        st.plotly_chart(px.line(result, x="min_support", y="seconds", color="algorithm", markers=True))
        st.dataframe(result, hide_index=True)
