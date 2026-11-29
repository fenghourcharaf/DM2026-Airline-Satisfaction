"""Association rules with Apriori and FP-Growth."""
import time

import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder

ALGORITHMS = {"Apriori": apriori, "FP-Growth": fpgrowth}


def encode(transactions) -> pd.DataFrame:
    encoder = TransactionEncoder()
    return pd.DataFrame(encoder.fit(transactions).transform(transactions), columns=encoder.columns_)


def from_table(df: pd.DataFrame) -> list:
    """Each row becomes a transaction of 'column=value' items; numbers are cut into 3 bins."""
    data = df.copy()
    for col in data.columns:
        if pd.api.types.is_numeric_dtype(data[col]) and data[col].nunique() > 5:
            data[col] = pd.qcut(data[col], 3, duplicates="drop").astype(object)
    return [[f"{c}={v}" for c, v in zip(data.columns, row) if pd.notna(v)]
            for row in data.itertuples(index=False, name=None)]


def mine(matrix, algorithm="Apriori", min_support=0.2, min_confidence=0.5, max_len=4):
    start = time.perf_counter()
    itemsets = ALGORITHMS[algorithm](matrix, min_support=min_support, use_colnames=True, max_len=max_len)
    seconds = time.perf_counter() - start
    if itemsets.empty:
        return itemsets, pd.DataFrame(), seconds
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    return itemsets.sort_values("support", ascending=False), rules.sort_values("lift", ascending=False), seconds


def readable(rules: pd.DataFrame) -> pd.DataFrame:
    cols = ["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]
    out = rules[cols].copy()
    for c in cols[:2]:
        out[c] = out[c].map(lambda s: ", ".join(sorted(map(str, s))))
    return out.reset_index(drop=True)


def benchmark(matrix, supports=(0.5, 0.3, 0.2, 0.1, 0.05)):
    rows = []
    for support in supports:
        for name, function in ALGORITHMS.items():
            start = time.perf_counter()
            found = function(matrix, min_support=support, max_len=4)
            rows.append({"min_support": support, "algorithm": name,
                         "seconds": time.perf_counter() - start, "itemsets": len(found)})
    return pd.DataFrame(rows)
