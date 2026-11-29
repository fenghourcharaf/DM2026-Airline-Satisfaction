"""Supervised learning: models, evaluation, tuning and class imbalance."""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import (GridSearchCV, KFold, LeaveOneOut, ShuffleSplit,
                                     StratifiedKFold, cross_val_score, learning_curve,
                                     train_test_split)
from sklearn.naive_bayes import CategoricalNB, GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from .preprocessing import Discretizer, build_preprocessor, prepare_features

SEED = 42
MODELS = {
    "k-NN": lambda: KNeighborsClassifier(),
    "Naive Bayes": lambda: GaussianNB(),
    "Categorical NB (Laplace)": lambda: CategoricalNB(alpha=1.0),
    "Decision Tree": lambda: DecisionTreeClassifier(max_depth=5, random_state=SEED),
    "SVM": lambda: SVC(random_state=SEED),
    "Logistic Regression": lambda: LogisticRegression(max_iter=2000),
    "SGD": lambda: SGDClassifier(random_state=SEED),
    "Random Forest": lambda: RandomForestClassifier(n_estimators=200, random_state=SEED),
    "AdaBoost": lambda: AdaBoostClassifier(random_state=SEED),
    "Gradient Boosting": lambda: GradientBoostingClassifier(random_state=SEED),
}
try:
    from xgboost import XGBClassifier
    MODELS["XGBoost"] = lambda: XGBClassifier(random_state=SEED, eval_metric="logloss")
except Exception:  # optional dependency
    pass

GRIDS = {
    "k-NN": {"n_neighbors": [3, 5, 7, 11, 15], "metric": ["euclidean", "manhattan", "cosine"]},
    "Naive Bayes": {"var_smoothing": [1e-9, 1e-7, 1e-5]},
    "Categorical NB (Laplace)": {"alpha": [0.5, 1.0, 2.0]},
    "Decision Tree": {"criterion": ["gini", "entropy"], "max_depth": [3, 5, 8, None], "ccp_alpha": [0.0, 0.01]},
    "SVM": {"C": [0.1, 1, 10], "kernel": ["linear", "rbf"], "gamma": ["scale", 0.1]},
    "Logistic Regression": {"C": [0.01, 0.1, 1, 10]},
    "SGD": {"alpha": [1e-4, 1e-3, 1e-2], "loss": ["hinge", "log_loss"]},
    "Random Forest": {"n_estimators": [100, 300], "max_depth": [5, 10, None]},
    "AdaBoost": {"n_estimators": [50, 150], "learning_rate": [0.5, 1.0]},
    "Gradient Boosting": {"n_estimators": [50, 150], "learning_rate": [0.05, 0.1], "max_depth": [2, 3]},
    "XGBoost": {"n_estimators": [100, 200], "max_depth": [3, 5], "learning_rate": [0.05, 0.1]},
}
BALANCING = ["None", "Class weights", "SMOTE", "Undersampling"]
SCORING = ["f1_macro", "accuracy", "balanced_accuracy", "recall_macro", "precision_macro"]


def split(df, target, features, test_size=0.2):
    data = df.dropna(subset=[target])
    X = prepare_features(data[features])
    encoder = LabelEncoder()
    y = encoder.fit_transform(data[target].astype(str))
    classes = list(encoder.classes_)
    if len(classes) < 2:
        raise ValueError("The target needs at least two classes.")
    if len(classes) > 20:
        raise ValueError("The target has more than 20 classes. Classification needs a categorical target.")
    if np.bincount(y).min() < 2:
        raise ValueError("Every class needs at least 2 rows.")
    parts = train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)
    return (*parts, classes)


def build_model(name, X, prep: dict, balancing="None", params=None):
    clf = MODELS[name]()
    if params:
        clf.set_params(**params)
    if balancing == "Class weights" and "class_weight" in clf.get_params():
        clf.set_params(class_weight="balanced")
    # categorical Naive Bayes needs category codes, not scaled numbers
    first = Discretizer() if name.startswith("Categorical NB") else build_preprocessor(X, **prep)
    steps = [("prep", first)]
    # resampling steps run during fit only, never on validation or test data
    if balancing == "SMOTE" and not name.startswith("Categorical NB"):
        steps.append(("balance", SMOTE(random_state=SEED, k_neighbors=3)))
    elif balancing == "Undersampling":
        steps.append(("balance", RandomUnderSampler(random_state=SEED)))
    return Pipeline(steps + [("clf", clf)])


def scores_of(model, X):
    """Continuous scores for ROC / PR curves, shape (n, n_classes)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)
    d = model.decision_function(X)
    return np.column_stack([-d, d]) if d.ndim == 1 else d


def evaluate(model, X_test, y_test, classes):
    pred = model.predict(X_test)
    average = "binary" if len(classes) == 2 else "macro"
    result = {"Accuracy": accuracy_score(y_test, pred),
              "Balanced accuracy": balanced_accuracy_score(y_test, pred),
              "Precision": precision_score(y_test, pred, average=average, zero_division=0),
              "Recall": recall_score(y_test, pred, average=average, zero_division=0),
              "F1": f1_score(y_test, pred, average=average, zero_division=0)}
    scores = scores_of(model, X_test)
    if len(classes) == 2:
        result["ROC AUC"] = roc_auc_score(y_test, scores[:, 1])  # column 1 = positive class
        result["Average precision"] = average_precision_score(y_test, scores[:, 1])
    else:
        onehot = label_binarize(y_test, classes=range(len(classes)))
        result["ROC AUC"] = roc_auc_score(onehot, scores, average="macro")
        result["Average precision"] = average_precision_score(onehot, scores, average="macro")
    return result


SLOW_MODELS = {"SVM": 8000, "k-NN": 30000}  # training rows


def limit_rows(X, y, n):
    """Stratified sample of at most n rows."""
    if len(X) <= n:
        return X, y
    X_small, _, y_small, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=SEED)
    return X_small, y_small


def compare(names, X_train, X_test, y_train, y_test, classes, prep, balancing):
    rows, fitted, errors = [], {}, {}
    for name in names:
        try:
            X_fit, y_fit = limit_rows(X_train, y_train, SLOW_MODELS.get(name, len(X_train)))
            model = build_model(name, X_train, prep, balancing).fit(X_fit, y_fit)
            rows.append({"Model": name, **evaluate(model, X_test, y_test, classes)})
            fitted[name] = model
        except Exception as exc:
            errors[name] = str(exc)
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("F1", ascending=False).reset_index(drop=True)
    return table, fitted, errors


def make_cv(kind, k):
    return {"K-Fold": KFold(k, shuffle=True, random_state=SEED),
            "Stratified K-Fold": StratifiedKFold(k, shuffle=True, random_state=SEED),
            "Shuffle Split": ShuffleSplit(k, test_size=0.2, random_state=SEED),
            "Leave-One-Out": LeaveOneOut()}[kind]


def cross_validate_model(model, X, y, kind="Stratified K-Fold", k=5, scoring="f1_macro"):
    if kind == "Leave-One-Out":
        scoring = "accuracy"  # a single test row makes the other metrics meaningless
    return cross_val_score(model, X, y, cv=make_cv(kind, k), scoring=scoring), scoring


def tune(name, X, y, prep, balancing, scoring="f1_macro", k=5):
    grid = {f"clf__{key}": value for key, value in GRIDS[name].items()}
    search = GridSearchCV(build_model(name, X, prep, balancing), grid,
                          cv=make_cv("Stratified K-Fold", k), scoring=scoring)
    return search.fit(X, y)


def curve(model, X, y, scoring="f1_macro", k=5):
    sizes, train, valid = learning_curve(model, X, y, cv=make_cv("Stratified K-Fold", k),
                                         scoring=scoring, train_sizes=np.linspace(0.2, 1.0, 6),
                                         shuffle=True, random_state=SEED)
    return sizes, train.mean(axis=1), valid.mean(axis=1)
