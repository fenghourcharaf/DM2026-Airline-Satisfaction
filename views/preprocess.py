import numpy as np
import pandas as pd
import streamlit as st

from dm import ui
from dm.preprocessing import ENCODERS, SCALERS, build_preprocessor, prepare_features

ui.header("Preprocessing", "Choose how to impute, scale and encode. These settings feed the models.")
df = ui.require_data()
prep = st.session_state.get("prep", {"num_impute": "median", "scaler": "Standard (z-score)", "encoder": "One-hot"})
a, b, c = st.columns(3)
impute = ["median", "mean", "most_frequent"]
prep = {"num_impute": a.selectbox("Numeric imputation", impute, impute.index(prep["num_impute"])),
        "scaler": b.selectbox("Scaling", list(SCALERS), list(SCALERS).index(prep["scaler"])),
        "encoder": c.selectbox("Categorical encoding", ENCODERS, ENCODERS.index(prep["encoder"]))}
st.session_state.prep = prep

cols = st.multiselect("Preview columns", df.columns, default=list(df.columns[:6]))
if cols:
    X = prepare_features(df[cols]).dropna(axis=1, how="all")
    out = build_preprocessor(X, **prep).fit_transform(X)
    st.metric("Features after transformation", out.shape[1])
    st.dataframe(pd.DataFrame(np.asarray(out)[:50]).round(3))
st.info("This preview is fitted on all rows for display only. During modelling, the same steps sit "
        "inside a Pipeline fitted on the training data, so the test set never leaks.")
with st.expander("Which choice when?"):
    st.markdown("- **k-NN, SVM, k-means** depend on distances: scale the data.\n"
                "- **Outliers:** prefer median imputation and robust scaling.\n"
                "- **One-hot** adds no false order. **Ordinal** suits ordered categories "
                "(here, alphabetical order is used). **Binary** limits the number of columns.")
