import numpy as np
import pandas as pd
import plotly.express as px
import plotly.figure_factory as ff
import streamlit as st
from scipy.cluster.hierarchy import linkage
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from dm import airline, clustering, ui
from dm.preprocessing import build_preprocessor, prepare_features, split_columns

ui.header("Clustering", "Find natural groups without labels, then judge their quality.")
df = ui.require_data()
prep = st.session_state.get("prep", {"num_impute": "median", "scaler": "Standard (z-score)", "encoder": "One-hot"})
numeric, categorical = split_columns(df)
default = [c for c in airline.RATINGS if c in df] if airline.is_airline(df) else numeric[:8]
features = st.multiselect("Features", df.columns, default=default)
if not features:
    st.info("Select at least one feature.")
    st.stop()
data = df.sample(min(len(df), clustering.MAX_ROWS), random_state=42)
if len(df) > clustering.MAX_ROWS:
    st.caption(f"A random sample of {clustering.MAX_ROWS} rows is used.")
usable = prepare_features(data[features]).dropna(axis=1, how="all")
X = np.asarray(build_preprocessor(usable, **prep).fit_transform(usable), dtype=float)
if len(X) < 10:
    st.warning("At least 10 rows are needed.")
    st.stop()

t1, t2, t3 = st.tabs(["Run", "Choose k and eps", "Dendrogram"])
with t1:
    a, b, c = st.columns(3)
    name = a.selectbox("Algorithm", clustering.ALGORITHMS)
    params = {}
    if name in ("DBSCAN", "OPTICS"):
        if name == "DBSCAN":
            params["eps"] = b.slider("eps", 0.05, 5.0, 0.8, 0.05)
        params["min_samples"] = c.slider("min_samples", 2, 30, 5)
    else:
        params["k"] = b.slider("Number of clusters k", 2, 10, 3)
        if name == "Agglomerative (AGNES)":
            params["linkage"] = c.selectbox("Linkage", ["ward", "complete", "average", "single"])
        elif name in ("k-Medoids", "Divisive (DIANA)"):
            params["metric"] = c.selectbox("Distance", ["euclidean", "cityblock", "cosine", "chebyshev"])
    truth = st.selectbox("True labels, if any (for external metrics only)",
                         [None, *[c_ for c_ in df.columns if c_ not in features and df[c_].nunique() <= 20]])
    if st.button("Cluster", type="primary"):
        with st.spinner("Clustering..."):
            labels = clustering.run(name, X, **params)
        st.session_state.clusters = dict(labels=labels, name=name, index=data.index, features=features,
                                         metrics=clustering.internal_metrics(X, labels))

    res = st.session_state.get("clusters")
    if res and res["features"] == features and res["index"].equals(data.index):
        labels = res["labels"]
        found = len(set(labels) - {-1})
        st.write(f"**{res['name']}** found **{found}** cluster(s), {int((labels == -1).sum())} noise point(s).")
        if res["metrics"]:
            for col, (key, value) in zip(st.columns(5), res["metrics"].items()):
                col.metric(key, f"{value:,.0f}" if value >= 1000 else f"{value:.3f}")
            st.caption("Higher is better for Silhouette, Dunn and Calinski-Harabasz; lower for WCSS and Davies-Bouldin.")
        else:
            st.warning("Internal metrics need at least two clusters. Adjust the parameters.")
        if truth:
            mask = data[truth].notna().to_numpy()
            scores = clustering.external_metrics(data[truth][mask].astype(str), labels[mask])
            st.write("External evaluation")
            for col, (key, value) in zip(st.columns(5), scores.items()):
                col.metric(key, f"{value:.3f}")
        shown = np.where(labels == -1, "noise", labels.astype(str))
        if X.shape[1] > 1:
            pca = PCA(2, random_state=42)
            xy = pca.fit_transform(X)
            st.plotly_chart(px.scatter(x=xy[:, 0], y=xy[:, 1], color=shown, labels={"x": "PC1", "y": "PC2", "color": "cluster"},
                                       title=f"PCA view ({pca.explained_variance_ratio_.sum():.0%} of variance)"))
        profile = data[features].assign(cluster=shown)
        st.write("Cluster profiles (numeric means)")
        st.dataframe(profile.groupby("cluster").mean(numeric_only=True).assign(size=profile.cluster.value_counts()))
        ui.download(data.assign(cluster=shown), "clustered.csv", "Download labelled data")

with t2:
    a, b = st.columns(2)
    rows = clustering.elbow(X)
    if rows:
        table = pd.DataFrame(rows, columns=["k", "WCSS", "Silhouette"])
        a.plotly_chart(px.line(table, x="k", y="WCSS", markers=True, title="Elbow method"))
        b.plotly_chart(px.line(table, x="k", y="Silhouette", markers=True, title="Silhouette by k"))
    n = st.slider("Neighbour used for the k-distance plot", 2, 20, 5)
    distances = NearestNeighbors(n_neighbors=n).fit(X).kneighbors(X)[0][:, -1]
    st.plotly_chart(px.line(y=np.sort(distances), title="k-distance plot: take eps near the bend",
                            labels={"x": "Points", "y": "Distance"}))

with t3:
    sample = X[np.random.default_rng(42).choice(len(X), min(len(X), 80), replace=False)]
    method = st.selectbox("Linkage method", ["ward", "complete", "average", "single"])
    fig = ff.create_dendrogram(sample, linkagefun=lambda d: linkage(d, method))
    fig.update_layout(height=500, title=f"Dendrogram on {len(sample)} points")
    st.plotly_chart(fig)
