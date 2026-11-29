import numpy as np
import pytest
from sklearn.datasets import make_blobs

from dm import airline, association, classification, cleaning, clustering, data
from dm.preprocessing import ENCODERS, SCALERS, build_preprocessor, prepare_features

PREP = {"num_impute": "median", "scaler": "Standard (z-score)", "encoder": "One-hot"}


@pytest.fixture(scope="module")
def anti():
    return cleaning.clean_antibiogram(data.demo_antibiogram(250))[0]


def test_cleaning(anti):
    assert set(anti["Gender"].dropna()) <= {"M", "F"}
    assert anti["Age"].dropna().between(0, 120).all()
    assert set(anti["CIP"].dropna()) <= {"R", "S", "I"}
    assert anti.duplicated().sum() == 0 and "Name" not in anti


@pytest.mark.parametrize("encoder", ENCODERS)
@pytest.mark.parametrize("scaler", SCALERS)
def test_preprocessing(anti, encoder, scaler):
    X = prepare_features(anti.drop(columns="MultiResistance"))
    out = build_preprocessor(X, "mean", scaler, encoder).fit_transform(X)
    assert not np.isnan(out).any()


@pytest.mark.parametrize("balancing", classification.BALANCING)
def test_all_models(anti, balancing):
    features = ["Age", "Gender", "Diabetes", "Hypertension", "Infection freq"]
    parts = classification.split(anti, "MultiResistance", features)
    table, fitted, errors = classification.compare(
        list(classification.MODELS), *parts, PREP, balancing)
    assert not errors
    assert len(table) == len(classification.MODELS)


def test_multiclass_cv_and_tuning():
    df = data.demo_iris()
    X_tr, X_te, y_tr, y_te, classes = classification.split(df, "species", list(df.columns[:4]))
    model = classification.build_model("SVM", X_tr, PREP).fit(X_tr, y_tr)
    assert classification.evaluate(model, X_te, y_te, classes)["ROC AUC"] > 0.9
    for kind in ["K-Fold", "Stratified K-Fold", "Shuffle Split", "Leave-One-Out"]:
        assert classification.cross_validate_model(model, X_tr, y_tr, kind)[0].mean() > 0.8
    assert classification.tune("k-NN", X_tr, y_tr, PREP, "None").best_score_ > 0.8


@pytest.mark.parametrize("name", clustering.ALGORITHMS)
def test_clustering(name):
    X, truth = make_blobs(200, centers=3, cluster_std=0.5, random_state=1)
    labels = clustering.run(name, X, k=3, eps=0.8)
    assert len(labels) == len(X)
    if name not in ("OPTICS", "DBSCAN"):
        assert clustering.external_metrics(truth, labels)["Adjusted Rand"] > 0.9
        assert clustering.internal_metrics(X, labels)["Silhouette"] > 0.5


def test_apriori_equals_fpgrowth():
    matrix = association.encode(data.demo_transactions())
    a = association.mine(matrix, "Apriori")[0]
    f = association.mine(matrix, "FP-Growth")[0]
    assert set(a["itemsets"]) == set(f["itemsets"])


def test_categorical_nb_handles_unknown_values():
    df = data.demo_iris()
    X_tr, X_te, y_tr, y_te, classes = classification.split(df, "species", list(df.columns[:4]))
    model = classification.build_model("Categorical NB (Laplace)", X_tr, PREP).fit(X_tr, y_tr)
    X_new = X_te.copy()
    X_new.iloc[0] = 999.0
    X_new.iloc[1] = np.nan
    assert len(model.predict(X_new)) == len(X_te)
    assert model.score(X_te, y_te) > 0.8


@pytest.mark.skipif(not airline.available(), reason="airline data not present")
def test_airline_cleaning():
    df, _ = airline.clean(airline.load("test").head(500))
    assert "id" not in df and "Total delay" in df
    assert airline.clean(airline.load("test").head(500), zero_as_missing=True)[0][airline.RATINGS].min().min() >= 1
    assert len(airline.to_transactions(df)) == len(df)
