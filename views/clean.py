import streamlit as st

from dm import airline, cleaning, ui

ui.header("Data cleaning", "Fix inconsistencies, derive features and remove what should not be there.")
ui.require_data()
raw = st.session_state.raw

st.caption("Cleaning always starts from the original file, so you can change options and apply again.")
preset = False
if cleaning.is_antibiogram(raw):
    preset = st.toggle("Antibiogram preset (practical work 1)", value=True,
                       help="Species names, R/S/I values, Age/Gender, risk factors, MultiResistance.")
flight = airline.is_airline(raw)
zero = False
if flight:
    preset = st.toggle("Airline preset", value=True, help="Identifiers, category names, derived features.")
    zero = st.checkbox("Treat a rating of 0 (not applicable) as missing", False)
with st.form("cleaning"):
    drop = st.multiselect("Columns to drop (identifiers, personal data, irrelevant)",
                          [] if preset else list(raw.columns))
    a, b, c = st.columns(3)
    strip = a.checkbox("Trim spaces", True)
    tokens = b.checkbox("Treat '?', 'N/A'... as missing", True)
    dup = c.checkbox("Remove duplicate rows", True)
    max_missing = st.slider("Drop columns with a missing share above", 0.1, 1.0, 1.0, 0.05)
    go = st.form_submit_button("Apply cleaning", type="primary")
if go:
    if preset:
        base, log = airline.clean(raw, zero) if flight else cleaning.clean_antibiogram(raw)
    else:
        base, log = raw, []
    df, more = cleaning.generic_clean(base, strip, tokens, dup, drop, max_missing)
    if preset:  # the preset already reported the duplicates it removed
        more = [m for m in more if m != "Removed 0 duplicate rows"]
    st.session_state.update(df=df, log=log + more)
    for key in ["results", "clusters", "rules"]:
        st.session_state.pop(key, None)
    st.rerun()

df = st.session_state.df
for line in st.session_state.log:
    st.write("✅", line)
before, after = st.columns(2)
before.subheader(f"Before · {raw.shape[0]} × {raw.shape[1]}")
before.dataframe(raw.head(50))
after.subheader(f"After · {df.shape[0]} × {df.shape[1]}")
after.dataframe(df.head(50))
st.info("Missing values are filled later, inside the model pipeline, using training data only.")
ui.download(df, "cleaned.csv", "Download cleaned data")
if "MultiResistance" in df:
    st.warning("MultiResistance is computed from the antibiotic columns. Do not use those columns "
               "(or ResistantFamilies) to predict it: that is target leakage.")
