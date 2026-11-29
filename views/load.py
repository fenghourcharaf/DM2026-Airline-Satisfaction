import pandas as pd
import streamlit as st

from dm import airline, data, ui

ui.header("Data collection", "Bring your own file or start with a demo dataset.")
if airline.available():
    with st.container(border=True):
        st.subheader("✈️ Airline Passenger Satisfaction")
        st.caption("The project dataset (training file, 103,904 passengers).")
        if st.button("Load airline data", type="primary"):
            ui.set_data(airline.load(), "Airline satisfaction")
            st.rerun()
left, right = st.columns(2)
with left:
    st.subheader("Upload")
    file = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls", "txt"])
    if file and st.button("Use this file", type="primary"):
        try:
            ui.set_data(data.load_file(file, file.name), file.name)
            st.rerun()
        except Exception as exc:
            st.error(f"Could not read the file: {exc}")
with right:
    st.subheader("Demo datasets")
    demo = st.selectbox("Dataset", list(data.DEMOS))
    st.caption("The antibiogram is randomly generated. Its results have no medical meaning.")
    if st.button("Load demo"):
        ui.set_data(data.DEMOS[demo](), demo)
        st.rerun()

if "df" in st.session_state:
    df = st.session_state.df
    st.divider()
    for col, (label, value) in zip(st.columns(4), [
            ("Rows", len(df)), ("Columns", df.shape[1]),
            ("Missing cells", int(df.isna().sum().sum())), ("Duplicates", int(df.duplicated().sum()))]):
        col.metric(label, f"{value:,}")
    st.dataframe(df.head(100))
    st.subheader("Column types")
    st.dataframe(pd.DataFrame({"column": df.columns, "type": df.dtypes.astype(str).values,
                               "missing %": (df.isna().mean() * 100).round(1).values,
                               "unique": df.nunique().values}), hide_index=True)
