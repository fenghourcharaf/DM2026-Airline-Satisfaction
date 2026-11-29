"""Data collection: file loading and built-in demo datasets (all synthetic or public)."""
import numpy as np
import pandas as pd
from sklearn.datasets import load_iris

ANTIBIOTICS = ["AMX/AMP", "GEN", "CIP", "DOX", "ERY", "CRO", "TC", "CTX", "TOB", "LZD"]


def load_file(file, name: str) -> pd.DataFrame:
    name = name.lower()
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    # sep=None lets pandas detect ',', ';' or tab
    try:
        return pd.read_csv(file, sep=None, engine="python", encoding="utf-8-sig")
    except UnicodeDecodeError:
        file.seek(0)
        return pd.read_csv(file, sep=None, engine="python", encoding="latin-1")


def demo_antibiogram(n: int = 600, seed: int = 42) -> pd.DataFrame:
    """Noisy SYNTHETIC antibiogram, shaped like the dataset of practical work 1."""
    rng = np.random.default_rng(seed)
    species = ["E.coli", "E.coi", "Kleb.pn", "Kleb.pneumoniae", "Ps.aer", "S.au"]
    yes_no = ["Yes", "y", "1", "true", "No", "n", "0", "false", "?"]
    rows = []
    for i in range(n):
        risk = rng.random()  # hidden factor, so that there is something to learn
        row = {"Souches": f"S{i}_{rng.choice(species)}"}
        age = int(np.clip(20 + 60 * risk + rng.normal(0, 10), 1, 100))
        if rng.random() < 0.02:
            age = 150
        row["Age/Gender"] = f"{age}/{rng.choice(['F', 'M', 'f', 'm'])}" if rng.random() > 0.03 else "?/?"
        for ab in ANTIBIOTICS:
            u = rng.random()
            value = "R" if u < 0.05 + 0.5 * risk else ("I" if u > 0.93 else "S")
            if rng.random() < 0.08:
                value = {"R": "resistant", "S": "Sensitive", "I": "intermediate"}[value]
            if rng.random() < 0.03:
                value = "?"
            row[ab] = value
        for col in ["Diabetes", "Hypertension", "Hospital before"]:
            positive = rng.random() < 0.1 + 0.7 * risk
            row[col] = rng.choice(yes_no[:4] if positive else yes_no[4:8])
        row["Infection freq"] = ["Never", "Rarely", "Regularly", "Often"][
            int(np.clip(risk * 4 + rng.normal(0, 0.7), 0, 3))]
        row["Name"] = f"Patient {i}"
        row["Notes"] = rng.choice(["", "check", "n/a"])
        rows.append(row)
    df = pd.DataFrame(rows)
    return pd.concat([df, df.sample(15, random_state=seed)], ignore_index=True)


def demo_iris() -> pd.DataFrame:
    iris = load_iris(as_frame=True)
    df = iris.frame.rename(columns={"target": "species"})
    df["species"] = df["species"].map(dict(enumerate(iris.target_names)))
    return df


def demo_transactions() -> list:
    """Bookstore transactions of practical work 7, exercise 2."""
    return [["Python", "DataScience", "SQL"], ["Python", "DataScience"], ["DataScience", "SQL"],
            ["Python", "SQL"], ["Python", "DataScience", "MachineLearning"],
            ["MachineLearning", "DeepLearning"], ["DataScience", "MachineLearning", "DeepLearning"],
            ["Python", "MachineLearning"], ["SQL", "DatabaseDesign"],
            ["DatabaseDesign", "SQL", "Python"]]


def random_transactions(n=5000, items=50, seed=42) -> list:
    rng = np.random.default_rng(seed)
    names = [f"item_{i:02d}" for i in range(items)]
    weights = 1 / np.arange(1, items + 1)
    weights /= weights.sum()
    return [list(rng.choice(names, size=rng.integers(2, 9), replace=False, p=weights)) for _ in range(n)]


DEMOS = {"Antibiogram (synthetic, noisy)": demo_antibiogram, "Iris": demo_iris}
