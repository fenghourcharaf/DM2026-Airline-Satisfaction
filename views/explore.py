import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from dm import ui
from dm.preprocessing import split_columns

ui.header("Data exploration", "Understand distributions, relationships and anomalies.")
df = ui.require_data()
if len(df) > 8000:
    st.caption(f"Charts and statistics use a random sample of 8,000 of the {len(df):,} rows.")
    df = df.sample(8000, random_state=42)
numeric, categorical = split_columns(df)
t1, t2, t3, t4, t5 = st.tabs(["Summary", "One variable", "Relationships", "Correlations", "Group by"])

with t1:
    st.dataframe(df.describe(include="all").T.astype(str))
    missing = (df.isna().mean() * 100).sort_values(ascending=False)
    if missing.max() > 0:
        st.plotly_chart(px.bar(missing[missing > 0], title="Missing values (%)").update_layout(showlegend=False))

with t2:
    col = st.selectbox("Column", df.columns)
    if col in numeric:
        a, b = st.columns(2)
        a.plotly_chart(px.histogram(df, x=col, title="Histogram"))
        b.plotly_chart(px.box(df, y=col, title="Box plot"))
        q1, q3 = df[col].quantile([0.25, 0.75])
        outliers = df[(df[col] < q1 - 1.5 * (q3 - q1)) | (df[col] > q3 + 1.5 * (q3 - q1))]
        st.write(f"**{len(outliers)}** outliers by the 1.5 × IQR rule.")
    else:
        counts = df[col].astype(str).value_counts().head(20).rename_axis(col).reset_index(name="count")
        a, b = st.columns(2)
        a.plotly_chart(px.bar(counts, x=col, y="count", title="Bar plot"))
        b.plotly_chart(px.pie(counts, names=col, values="count", title="Pie chart"))

with t3:
    a, b, c = st.columns(3)
    x = a.selectbox("X", df.columns)
    y = b.selectbox("Y", df.columns, index=min(1, df.shape[1] - 1))
    hue = c.selectbox("Colour", [None, *categorical])
    if x in numeric and y in numeric:
        st.plotly_chart(px.scatter(df, x=x, y=y, color=hue, marginal_x="histogram", marginal_y="histogram"))
    elif x in numeric or y in numeric:
        st.plotly_chart(px.box(df, x=x, y=y, color=hue))
    elif x != y:
        table = pd.crosstab(df[x], df[y])
        st.plotly_chart(px.imshow(table, text_auto=True, color_continuous_scale="Blues", title="Cross table"))
    if len(numeric) > 1 and st.checkbox("Show pair plot (first 5 numeric columns)"):
        st.plotly_chart(px.scatter_matrix(df, dimensions=numeric[:5], color=hue, height=750))

with t4:
    if len(numeric) < 2:
        st.info("At least two numeric columns are needed.")
    else:
        method = st.radio("Method", ["pearson", "spearman"], horizontal=True)
        corr = df[numeric].corr(method=method)
        st.plotly_chart(px.imshow(corr, text_auto=".2f" if len(numeric) <= 15 else False, zmin=-1, zmax=1,
                                  color_continuous_scale="RdBu_r", height=600))

with t5:
    if not categorical:
        st.info("No categorical column to group by.")
    else:
        group = st.selectbox("Group by", categorical)
        value = st.selectbox("Analyse", [c for c in df.columns if c != group])
        if value in numeric:
            table = df.groupby(group)[value].agg(["count", "mean", "median", "std", "min", "max"])
            st.dataframe(table)
            st.plotly_chart(px.bar(table.reset_index(), x=group, y="mean", title=f"Mean {value}"))
        else:
            table = pd.crosstab(df[group], df[value], normalize="index") * 100
            st.dataframe(table.round(1))
            st.plotly_chart(px.bar(table, title=f"{value} within each {group} (%)"))
