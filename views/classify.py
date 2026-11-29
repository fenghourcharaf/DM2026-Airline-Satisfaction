import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.inspection import permutation_importance
from sklearn.metrics import (classification_report, confusion_matrix, precision_recall_curve,
                             precision_score, recall_score, f1_score, roc_curve)

from dm import classification as clf
from dm import ui
from dm.preprocessing import prepare_features

ui.header("Classification", "Train, compare, evaluate, tune and predict.")
df = ui.require_data()
prep = st.session_state.get("prep", {"num_impute": "median", "scaler": "Standard (z-score)", "encoder": "One-hot"})

with st.form("train"):
    preferred = next((c for c in ["MultiResistance", "satisfaction"] if c in df), df.columns[-1])
    guess = list(df.columns).index(preferred)
    target = st.selectbox("Target to predict", df.columns, index=guess)
    leaky = {"ResistantFamilies", "MultiResistance", "Unnamed: 0", "id"}
    if target == "MultiResistance":
        from dm.data import ANTIBIOTICS
        leaky |= set(ANTIBIOTICS)
    chosen = st.multiselect("Features (leave empty for all safe columns)", df.columns)
    a, b, c = st.columns([2, 1, 1])
    names = a.multiselect("Models", list(clf.MODELS), default=list(clf.MODELS)[:5])
    max_rows = st.select_slider("Maximum rows used (a stratified sample keeps the app fast)",
                                [2000, 5000, 10000, 20000, 50000, 150000], value=10000)
    test_size = b.slider("Test share", 0.1, 0.4, 0.2, 0.05)
    balancing = c.selectbox("Class imbalance", clf.BALANCING,
                            help="Class weights apply only to models that support them.")
    go_train = st.form_submit_button("Train and compare", type="primary")

if go_train:
    features = [f for f in (chosen or df.columns) if f != target and (chosen or f not in leaky)]
    features = [f for f in features if df[f].notna().any()]
    # text columns with too many distinct values are identifiers, not features
    if not chosen:
        features = [f for f in features if pd.api.types.is_numeric_dtype(df[f]) or df[f].nunique() <= 50]
    try:
        if not features or not names:
            raise ValueError("Select at least one feature and one model.")
        rows = df.sample(min(len(df), max_rows), random_state=42)
        X_tr, X_te, y_tr, y_te, classes = clf.split(rows, target, features, test_size)
        with st.spinner("Training..."):
            table, fitted, errors = clf.compare(names, X_tr, X_te, y_tr, y_te, classes, prep, balancing)
        for name, message in errors.items():
            st.warning(f"{name} failed: {message}")
        if table.empty:
            raise ValueError("No model could be trained.")
        st.session_state.results = dict(table=table, fitted=fitted, data=(X_tr, X_te, y_tr, y_te),
                                        classes=classes, target=target, features=features,
                                        prep=prep, balancing=balancing)
    except ValueError as exc:
        st.error(str(exc))

if "results" not in st.session_state:
    st.stop()
r = st.session_state.results
X_tr, X_te, y_tr, y_te = r["data"]
classes, binary = r["classes"], len(r["classes"]) == 2

st.subheader(f"Leaderboard · target: {r['target']}")
st.caption("SVM is trained on at most 8,000 rows and k-NN on 30,000.")
st.caption(f"{len(X_tr)} training rows, {len(X_te)} test rows, features: {', '.join(r['features'])}"
           + (f". Positive class: {classes[1]}" if binary else ". Precision, recall and F1 are macro averages."))
st.dataframe(r["table"].style.format(precision=3).highlight_max(
    subset=r["table"].columns[1:], color="#DDD6FE"), hide_index=True)
ui.download(r["table"], "leaderboard.csv", "Download leaderboard")
share = np.bincount(y_tr) / len(y_tr)
if share.min() < 0.2:
    st.warning(f"Imbalanced classes (smallest: {share.min():.0%}). Judge by F1, recall and average precision.")

name = st.selectbox("Inspect a model", r["table"]["Model"])
model = r["fitted"][name]
tabs = st.tabs(["Confusion matrix", "ROC and PR", "Threshold", "Cross-validation",
                "Grid search", "Learning curve", "Importance", "Predict"])

with tabs[0]:
    pred = model.predict(X_te)
    matrix = confusion_matrix(y_te, pred, labels=range(len(classes)))
    st.plotly_chart(px.imshow(matrix, x=classes, y=classes, text_auto=True, color_continuous_scale="Blues",
                              labels=dict(x="Predicted", y="Actual")))
    if binary:
        tn, fp, fn, tp = matrix.ravel()
        st.write(f"False positives (type I): **{fp}** · False negatives (type II): **{fn}**")
    st.code(classification_report(y_te, pred, labels=range(len(classes)), target_names=classes, zero_division=0))

with tabs[1]:
    scores = clf.scores_of(model, X_te)
    roc, pr = go.Figure(), go.Figure()
    for i in ([1] if binary else range(len(classes))):
        truth = (y_te == i).astype(int)
        fpr, tpr, _ = roc_curve(truth, scores[:, i])
        precision, recall, _ = precision_recall_curve(truth, scores[:, i])
        roc.add_scatter(x=fpr, y=tpr, name=classes[i])
        pr.add_scatter(x=recall, y=precision, name=classes[i])
    roc.add_scatter(x=[0, 1], y=[0, 1], name="Chance", line=dict(dash="dash", color="gray"))
    roc.update_layout(title="ROC curve", xaxis_title="False positive rate", yaxis_title="True positive rate")
    pr.update_layout(title="Precision-recall curve", xaxis_title="Recall", yaxis_title="Precision")
    a, b = st.columns(2)
    a.plotly_chart(roc)
    b.plotly_chart(pr)

with tabs[2]:
    if binary and hasattr(model, "predict_proba"):
        threshold = st.slider("Decision threshold", 0.05, 0.95, 0.5, 0.05)
        p = (model.predict_proba(X_te)[:, 1] >= threshold).astype(int)
        for col, (label, fn_) in zip(st.columns(3), [("Precision", precision_score),
                                                     ("Recall", recall_score), ("F1", f1_score)]):
            col.metric(label, f"{fn_(y_te, p, zero_division=0):.3f}")
        st.caption("This explores the trade-off on test data. Choose a final threshold on validation data.")
    else:
        st.info("Available for binary targets and models that output probabilities.")

with tabs[3]:
    a, b, c = st.columns(3)
    kind = a.selectbox("Strategy", ["Stratified K-Fold", "K-Fold", "Shuffle Split", "Leave-One-Out"])
    k = b.slider("Folds / splits", 3, 10, 5)
    scoring = c.selectbox("Metric", clf.SCORING)
    if kind == "Leave-One-Out":
        st.caption("Trains one model per row and always reports accuracy. It can be slow.")
    if st.button("Run cross-validation"):
        try:
            with st.spinner("Running..."):
                values, used = clf.cross_validate_model(model, X_tr, y_tr, kind, k, scoring)
            st.metric(f"Mean {used}", f"{values.mean():.3f} ± {values.std():.3f}")
            if kind != "Leave-One-Out":
                st.plotly_chart(px.bar(x=range(1, len(values) + 1), y=values, labels={"x": "Fold", "y": used}))
        except ValueError as exc:
            st.error(str(exc))

with tabs[4]:
    st.write("Search space:", clf.GRIDS[name])
    scoring = st.selectbox("Optimise", clf.SCORING, key="grid_scoring")
    if st.button("Run grid search"):
        try:
            with st.spinner("Searching..."):
                search = clf.tune(name, X_tr, y_tr, r["prep"], r["balancing"], scoring)
            st.success(f"Best cross-validation {scoring}: {search.best_score_:.3f}")
            st.json({k.replace("clf__", ""): v for k, v in search.best_params_.items()})
            st.write("Test set performance of the tuned model:")
            st.dataframe(pd.DataFrame([clf.evaluate(search.best_estimator_, X_te, y_te, classes)]), hide_index=True)
        except ValueError as exc:
            st.error(str(exc))

with tabs[5]:
    if st.button("Draw learning curve"):
        try:
            with st.spinner("Running..."):
                sizes, train, valid = clf.curve(model, X_tr, y_tr)
            fig = go.Figure()
            fig.add_scatter(x=sizes, y=train, name="Training")
            fig.add_scatter(x=sizes, y=valid, name="Validation")
            fig.update_layout(xaxis_title="Training rows", yaxis_title="F1 macro")
            st.plotly_chart(fig)
            st.write("A large gap suggests **overfitting**. Two low curves suggest **underfitting**.")
        except ValueError as exc:
            st.error(str(exc))

with tabs[6]:
    if st.button("Compute permutation importance"):
        imp = permutation_importance(model, X_te, y_te, n_repeats=8, random_state=42, scoring="f1_macro")
        table = pd.DataFrame({"feature": X_te.columns, "importance": imp.importances_mean})
        st.plotly_chart(px.bar(table.sort_values("importance"), x="importance", y="feature", orientation="h"))

with tabs[7]:
    with st.form("predict"):
        values = {}
        columns = st.columns(3)
        for i, f in enumerate(r["features"]):
            slot = columns[i % 3]
            if pd.api.types.is_numeric_dtype(X_tr[f]):
                median = X_tr[f].median()
                values[f] = slot.number_input(f, value=0.0 if pd.isna(median) else float(median))
            else:
                values[f] = slot.selectbox(f, sorted(X_tr[f].dropna().unique()))
        if st.form_submit_button("Predict"):
            row = prepare_features(pd.DataFrame([values]))
            st.success(f"Predicted {r['target']}: **{classes[model.predict(row)[0]]}**")
