"""Row-wise cleaning. Nothing here learns statistics, so it is safe before the train/test split."""
import numpy as np
import pandas as pd

from .data import ANTIBIOTICS

SPECIES = {"E.coli": "Escherichia coli", "E.coi": "Escherichia coli",
           "Kleb.pn": "Klebsiella pneumoniae", "Kleb.pneumoniae": "Klebsiella pneumoniae",
           "Ps.aer": "Pseudomonas aeruginosa", "S.au": "Staphylococcus aureus"}
FAMILIES = {"beta_lactams": ["AMX/AMP", "CRO", "CTX"], "quinolones": ["CIP"],
            "aminosides": ["GEN", "TOB"], "tetracyclines": ["DOX", "TC"],
            "macrolides": ["ERY"], "oxazolidinones": ["LZD"]}
MISSING_TOKENS = ["", "?", "??", "na", "n/a", "nan", "null", "none", "missing", "-"]


def generic_clean(df, strip=True, missing_tokens=True, drop_duplicates=True,
                  drop_columns=(), max_missing=1.0):
    out, log = df.copy(), []
    if drop_columns:
        out = out.drop(columns=list(drop_columns), errors="ignore")
        log.append(f"Dropped columns: {', '.join(drop_columns)}")
    for col in out.columns:
        if pd.api.types.is_numeric_dtype(out[col]) or pd.api.types.is_datetime64_any_dtype(out[col]):
            continue
        s = out[col].astype(object)
        if strip:
            s = s.map(lambda v: v.strip() if isinstance(v, str) else v)
        if missing_tokens:
            s = s.map(lambda v: np.nan if isinstance(v, str) and v.lower() in MISSING_TOKENS else v)
        # text columns that only hold numbers become numeric
        converted = pd.to_numeric(s, errors="coerce")
        out[col] = converted if s.notna().any() and converted.notna().sum() == s.notna().sum() else s
    if max_missing < 1:
        drop = [c for c in out.columns if out[c].isna().mean() > max_missing]
        out = out.drop(columns=drop)
        log.append(f"Dropped {len(drop)} column(s) with more than {max_missing:.0%} missing")
    if drop_duplicates:
        before = len(out)
        out = out.drop_duplicates()
        log.append(f"Removed {before - len(out)} duplicate rows")
    return out.reset_index(drop=True), log


def is_antibiogram(df) -> bool:
    return "Souches" in df.columns and "Age/Gender" in df.columns


def clean_antibiogram(df):
    """The steps of practical work 1."""
    out, log = df.copy(), []
    species = out["Souches"].astype("string").str.split("_").str[-1].str.strip()
    out["Souches"] = species.replace(SPECIES).astype(object)
    log.append("Standardized bacterial species names")

    codes = {"R": "R", "RESISTANT": "R", "S": "S", "SENSITIVE": "S", "I": "I", "INTERMEDIATE": "I"}
    present = [c for c in ANTIBIOTICS if c in out.columns]
    for col in present:
        out[col] = out[col].map(lambda v: codes.get(str(v).strip().upper(), np.nan))
    log.append(f"Normalized {len(present)} antibiotic columns to R / S / I")

    parts = out["Age/Gender"].astype("string").str.split("/", n=1, expand=True).reindex(columns=[0, 1])
    age = pd.to_numeric(parts[0], errors="coerce").astype(float)
    out["Age"] = age.where(age.between(0, 120))
    out["Gender"] = parts[1].str.strip().str.upper().str[:1].astype(object).map({"M": "M", "F": "F"})
    log.append("Split Age/Gender; ages outside 0-120 set to missing")

    yes_no = {**{k: "Yes" for k in ["yes", "y", "true", "1", "1.0"]},
              **{k: "No" for k in ["no", "n", "false", "0", "0.0"]}}
    for col in ["Diabetes", "Hypertension", "Hospital before"]:
        if col in out.columns:
            out[col] = out[col].map(lambda v: yes_no.get(str(v).strip().lower(), np.nan))
    log.append("Recoded risk factors to Yes / No")

    if "Infection freq" in out.columns:
        order = {"never": 0, "rarely": 1, "regularly": 2, "often": 3}
        out["Infection freq"] = out["Infection freq"].map(lambda v: order.get(str(v).strip().lower(), np.nan))
        log.append("Encoded infection frequency as 0-3")

    count = sum(out[[c for c in fam if c in out.columns]].eq("R").any(axis=1).astype(int)
                for fam in FAMILIES.values())
    out["ResistantFamilies"] = count
    out["MultiResistance"] = np.where(count >= 3, "Yes", "No")
    log.append("Created MultiResistance (resistant in at least 3 families)")

    drop = [c for c in ["Name", "Email", "Address", "Notes", "Collection Date", "Age/Gender"] if c in out.columns]
    out = out.drop(columns=drop)
    log.append(f"Dropped metadata and personal columns: {', '.join(drop)}")
    before = len(out)
    out = out.drop_duplicates().reset_index(drop=True)
    log.append(f"Removed {before - len(out)} duplicate rows")
    return out, log
