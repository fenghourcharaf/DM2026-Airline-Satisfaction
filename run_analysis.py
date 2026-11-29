"""Full data mining study of the airline data. Run:  python run_analysis.py

Models are chosen by cross-validation on train.csv. test.csv is used only for the final scores.
Writes tables to reports/tables, figures to reports/figures and facts to reports/summary.json.
"""
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, f1_score, precision_score, recall_score
from sklearn.model_selection import cross_val_score, train_test_split

from dm import airline, association, clustering
from dm import classification as clf
from dm.preprocessing import build_preprocessor, prepare_features

FIG, TAB = ROOT / "reports" / "figures", ROOT / "reports" / "tables"
COLORS = ["#4F46E5", "#E69F00", "#009E73", "#CC79A7"]
PREP = {"num_impute": "median", "scaler": "Standard (z-score)", "encoder": "One-hot"}
facts = {}


def save(name):
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=130)
    plt.close("all")


def table(frame, name):
    frame.to_csv(TAB / f"{name}.csv", index=False)
    print(f"\n== {name}\n{frame.round(3).to_string(index=False)}", flush=True)


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    TAB.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "axes.prop_cycle": plt.cycler(color=COLORS)})

    # 1. collection and cleaning
    raw_train, raw_test = airline.load("train"), airline.load("test")
    train, log = airline.clean(raw_train)
    test = airline.clean(raw_test)[0]
    facts.update(train_rows=len(train), test_rows=len(test), columns=raw_train.shape[1], cleaning=log,
                 missing_arrival=int(raw_train["Arrival Delay in Minutes"].isna().sum()),
                 positive_share=float((train[airline.TARGET] == airline.POSITIVE).mean()))

    # 2. exploration (training data only)
    sat = (train[airline.TARGET] == airline.POSITIVE).astype(int)
    train[airline.TARGET].value_counts().plot.bar(rot=0, color=COLORS[:2], title="Target distribution")
    save("target")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, col in zip(axes, ["Class", "Type of Travel", "Customer Type"]):
        rate = sat.groupby(train[col]).mean() * 100
        rate.plot.bar(ax=ax, rot=0, title=f"Satisfied (%) by {col}", ylim=(0, 100))
        ax.set_xlabel("")
        facts[f"rate_{col}"] = rate.round(1).to_dict()
    save("segments")
    means = train.groupby(airline.TARGET)[airline.RATINGS].mean().T
    ax = means.sort_values(airline.POSITIVE).plot.barh(figsize=(9, 6.5), title="Mean rating by satisfaction")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.07), ncol=2, frameon=False)
    save("ratings")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    for ax, col in zip(axes, ["Age", "Flight Distance", "Departure Delay in Minutes"]):
        ax.hist(train[col].dropna(), bins=40)
        ax.set_title(col)
        if col.startswith("Departure"):
            ax.set_yscale("log")
    save("distributions")
    numeric = train.select_dtypes("number").assign(satisfied=sat)
    corr = numeric.corr(method="spearman")
    plt.figure(figsize=(10, 8))
    plt.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    plt.xticks(range(len(corr)), corr.columns, rotation=90, fontsize=8)
    plt.yticks(range(len(corr)), corr.columns, fontsize=8)
    plt.colorbar(shrink=0.8)
    plt.title("Spearman correlation")
    save("correlation")
    outliers = []
    for col in ["Age", "Flight Distance", "Departure Delay in Minutes", "Arrival Delay in Minutes"]:
        q1, q3 = train[col].quantile([0.25, 0.75])
        outside = (train[col] < q1 - 1.5 * (q3 - q1)) | (train[col] > q3 + 1.5 * (q3 - q1))
        outliers.append({"feature": col, "mean": train[col].mean(), "median": train[col].median(),
                         "max": train[col].max(), "IQR outliers %": outside.mean() * 100})
    table(pd.DataFrame(outliers), "outliers")

    # 3. features
    features = [c for c in train.columns if c != airline.TARGET]
    X, X_test = prepare_features(train[features]), prepare_features(test[features])
    y = (train[airline.TARGET] == airline.POSITIVE).astype(int).to_numpy()
    y_test = (test[airline.TARGET] == airline.POSITIVE).astype(int).to_numpy()
    classes = ["neutral or dissatisfied", "satisfied"]
    X_cv, y_cv = clf.limit_rows(X, y, 12000)  # sample for the costly experiments

    # preprocessing choices compared by cross-validation
    rows = []
    for scaler in ["Standard (z-score)", "Min-Max", "Robust (IQR)", "None"]:
        model = clf.build_model("k-NN", X_cv, {**PREP, "scaler": scaler})
        rows.append({"experiment": "k-NN scaling", "choice": scaler,
                     "F1": cross_val_score(model, X_cv, y_cv, cv=clf.make_cv("Stratified K-Fold", 5), scoring="f1").mean()})
    for zero in [False, True]:
        alt = prepare_features(airline.clean(raw_train, zero)[0][features])
        a, b = clf.limit_rows(alt, y, 12000)
        model = clf.build_model("Logistic Regression", a, PREP)
        rows.append({"experiment": "rating 0 (logistic regression)", "choice": "missing" if zero else "own level",
                     "F1": cross_val_score(model, a, b, cv=clf.make_cv("Stratified K-Fold", 5), scoring="f1").mean()})
    table(pd.DataFrame(rows), "preprocessing")

    # 4. classification: cross-validation for selection
    rows = []
    for name in clf.MODELS:
        start = time.time()
        values = cross_val_score(clf.build_model(name, X_cv, PREP), X_cv, y_cv,
                                 cv=clf.make_cv("Stratified K-Fold", 5), scoring="f1")
        rows.append({"Model": name, "CV F1": values.mean(), "std": values.std(), "seconds": time.time() - start})
        print(name, round(values.mean(), 4), flush=True)
    cv = pd.DataFrame(rows).sort_values("CV F1", ascending=False)
    table(cv, "cross_validation")
    best = cv.iloc[0]["Model"]

    # grid search on the selected model
    search = clf.tune(best, X_cv, y_cv, PREP, "None", scoring="f1", k=3)
    params = {k.replace("clf__", ""): v for k, v in search.best_params_.items()}
    facts.update(best_model=best, best_params=params, tuned_cv_f1=float(search.best_score_))

    # imbalance strategies
    rows = []
    for strategy in clf.BALANCING:
        model = clf.build_model("Logistic Regression", X_cv, PREP, strategy)
        row = {"strategy": strategy}
        for metric in ["f1", "recall", "precision"]:
            row[metric] = cross_val_score(model, X_cv, y_cv, cv=clf.make_cv("Stratified K-Fold", 5), scoring=metric).mean()
        rows.append(row)
    table(pd.DataFrame(rows), "imbalance")

    # threshold chosen on a validation split, never on the test file
    X_fit, X_val, y_fit, y_val = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = clf.build_model(best, X_fit, PREP, params=params).fit(X_fit, y_fit)
    p = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
    if p is not None:
        rows = [{"threshold": t, "precision": precision_score(y_val, p >= t), "recall": recall_score(y_val, p >= t),
                 "F1": f1_score(y_val, p >= t)} for t in np.arange(0.3, 0.71, 0.05).round(2)]
        table(pd.DataFrame(rows), "threshold")

    # 5. final evaluation on test.csv
    results, fitted, errors = clf.compare(list(clf.MODELS), X, X_test, y, y_test, classes, PREP, "None")
    assert not errors, errors
    tuned = clf.build_model(best, X, PREP, params=params).fit(X, y)
    final = clf.evaluate(tuned, X_test, y_test, classes)
    table(results, "test_results")
    table(pd.DataFrame([{"Model": f"{best} (tuned)", **final}]), "final_model")
    facts["final"] = {k: float(v) for k, v in final.items()}
    facts["train_f1"] = float(f1_score(y, tuned.predict(X)))
    pred = tuned.predict(X_test)
    ConfusionMatrixDisplay.from_predictions(y_test, pred, display_labels=["not satisfied", "satisfied"], cmap="Blues")
    plt.title(f"{best} (tuned) on test.csv")
    save("confusion")
    for display, name in [(RocCurveDisplay, "roc"), (PrecisionRecallDisplay, "pr")]:
        ax = plt.subplots(figsize=(7, 5))[1]
        for label in results["Model"].head(4):
            display.from_predictions(y_test, clf.scores_of(fitted[label], X_test)[:, 1], name=label, ax=ax)
        ax.set_title("ROC curves" if name == "roc" else "Precision-recall curves")
        save(name)
    sizes, tr, va = clf.curve(clf.build_model(best, X_cv, PREP, params=params), X_cv, y_cv, scoring="f1", k=3)
    plt.figure(figsize=(7, 4))
    plt.plot(sizes, tr, "o-", label="training")
    plt.plot(sizes, va, "o-", label="validation")
    plt.xlabel("training rows")
    plt.ylabel("F1")
    plt.legend()
    plt.title(f"Learning curve: {best}")
    save("learning_curve")
    a, b = clf.limit_rows(X_val, y_val, 5000)
    imp = permutation_importance(model, a, b, n_repeats=5, random_state=42, scoring="f1")
    importance = pd.DataFrame({"feature": features, "importance": imp.importances_mean}).sort_values("importance", ascending=False)
    table(importance, "importance")
    importance.head(10)[::-1].plot.barh(x="feature", y="importance", legend=False, figsize=(8, 4.5),
                                        title="Permutation importance (drop in F1)")
    save("importance")

    # 6. clustering on the service ratings
    sample = train.sample(2000, random_state=42)
    Z = build_preprocessor(sample[airline.RATINGS]).fit_transform(sample[airline.RATINGS])
    truth = sample[airline.TARGET]
    elbow = pd.DataFrame(clustering.elbow(Z, 8), columns=["k", "WCSS", "Silhouette"])
    table(elbow, "elbow")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, col in zip(axes, ["WCSS", "Silhouette"]):
        ax.plot(elbow["k"], elbow[col], "o-")
        ax.set_title(f"{col} by k")
    save("elbow")
    rows, kmeans = [], None
    for name in clustering.ALGORITHMS:
        labels = clustering.run(name, Z, k=3, eps=2.5, min_samples=10)
        if name == "k-Means":
            kmeans = labels
        rows.append({"algorithm": name, "clusters": len(set(labels) - {-1}), "noise": int((labels == -1).sum()),
                     **clustering.internal_metrics(Z, labels), **clustering.external_metrics(truth, labels)})
    table(pd.DataFrame(rows), "clustering")
    profile = sample[airline.RATINGS].groupby(kmeans).mean()
    profile["passengers"] = pd.Series(kmeans).value_counts()
    profile["satisfied %"] = (truth == airline.POSITIVE).groupby(kmeans).mean() * 100
    table(profile.rename_axis("cluster").reset_index(), "cluster_profiles")
    xy = PCA(2, random_state=42).fit_transform(Z)
    plt.figure(figsize=(7, 5))
    for c in np.unique(kmeans):
        plt.scatter(*xy[kmeans == c].T, s=8, label=f"cluster {c}")
    plt.legend()
    plt.title("k-Means (k=3), PCA view")
    save("clusters")

    # 7. association rules
    matrix = association.encode(airline.to_transactions(train.sample(20000, random_state=42)))
    found_a = association.mine(matrix, "Apriori", 0.08, 0.7, max_len=4)
    found_f = association.mine(matrix, "FP-Growth", 0.08, 0.7, max_len=4)
    assert set(found_a[0]["itemsets"]) == set(found_f[0]["itemsets"])
    facts.update(itemsets=len(found_a[0]), rules=len(found_a[1]))
    rules = association.readable(found_a[1])
    for value, name in [("satisfied", "rules_satisfied"), ("neutral or dissatisfied", "rules_dissatisfied")]:
        chosen = rules[(rules["consequents"] == f"{airline.TARGET}={value}") & (rules["lift"] > 1.2)]
        table(chosen.sort_values(["lift", "support"], ascending=False).head(8)
              [["antecedents", "consequents", "support", "confidence", "lift"]], name)
    bench = association.benchmark(matrix, supports=(0.4, 0.3, 0.2, 0.1, 0.05))
    table(bench, "benchmark")

    (ROOT / "reports" / "summary.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    print(json.dumps(facts, indent=2))
    from make_report import build
    build()


if __name__ == "__main__":
    main()
