"""Everything specific to the Airline Passenger Satisfaction dataset."""
from pathlib import Path

import numpy as np
import pandas as pd

RAW = Path(__file__).resolve().parents[2] / "data" / "raw"
TARGET, POSITIVE = "satisfaction", "satisfied"
RATINGS = ["Inflight wifi service", "Departure/Arrival time convenient", "Ease of Online booking",
           "Gate location", "Food and drink", "Online boarding", "Seat comfort",
           "Inflight entertainment", "On-board service", "Leg room service", "Baggage handling",
           "Checkin service", "Inflight service", "Cleanliness"]
IDENTIFIERS = ["Unnamed: 0", "id"]


def available() -> bool:
    return (RAW / "train.csv").exists()


def load(split="train") -> pd.DataFrame:
    return pd.read_csv(RAW / f"{split}.csv")


def is_airline(df) -> bool:
    return TARGET in df.columns and "Inflight wifi service" in df.columns


def clean(df, zero_as_missing=False, features=True):
    """Row-wise cleaning only. Missing values are imputed later, inside the model pipeline."""
    out = df.drop(columns=[c for c in IDENTIFIERS if c in df.columns])
    log = ["Dropped the row index and passenger id (identifiers, no predictive meaning)"]
    for col in out.select_dtypes(exclude="number").columns:
        out[col] = out[col].astype(str).str.strip().astype(object)
    out["Customer Type"] = out["Customer Type"].str.capitalize()
    out["Type of Travel"] = out["Type of Travel"].str.capitalize()
    log.append("Harmonised the capitalisation of categories")
    ratings = [c for c in RATINGS if c in out.columns]
    zeros = int(out[ratings].eq(0).sum().sum())
    if zero_as_missing:
        out[ratings] = out[ratings].replace(0, np.nan)
        log.append(f"Marked {zeros:,} rating(s) equal to 0 (not applicable) as missing")
    else:
        log.append(f"Kept {zeros:,} rating(s) equal to 0 as their own level (not applicable)")
    if features:
        out["Total delay"] = out["Departure Delay in Minutes"] + out["Arrival Delay in Minutes"]
        out["Mean service rating"] = out[ratings].mean(axis=1).round(3)
        log.append("Created Total delay and Mean service rating")
    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    log.append(f"Removed {before - len(out)} duplicate rows")
    return out, log


def to_transactions(df) -> list:
    """One passenger = one basket of readable items. Ratings: low 1-2, medium 3, high 4-5."""
    columns = {c: df[c].map(lambda v, c=c: f"{c}={v}") for c in ["Class", "Type of Travel", "Customer Type", TARGET]}
    for c in ["Online boarding", "Inflight wifi service", "Inflight entertainment", "Seat comfort",
              "Leg room service", "Cleanliness"]:
        level = pd.cut(df[c], [0, 2, 3, 5], labels=["low", "medium", "high"])  # 0 gives no item
        columns[c] = level.astype(object).map(lambda v, c=c: f"{c}={v}", na_action="ignore")
    table = pd.DataFrame(columns)
    return [[v for v in row if pd.notna(v)] for row in table.itertuples(index=False, name=None)]
