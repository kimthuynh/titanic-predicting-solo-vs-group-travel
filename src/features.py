import re
import pandas as pd
import numpy as np
from typing import List, Tuple, Dict

#Flag columns that use to define target (IsAlong)
#These columns will be excluded from the feature sets.
LEAKAGE_COLUMNS = {"sibsp", "Parch", "IsAlone"}

def _extract_title(name: str) -> str:
    if not isinstance(name, str) or not name:
        return "Unknown"
    m = re.search(r",\s*([^\.]+)\.", name)
    return m.group(1).strip() if m else "Unknown"

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Title from Name
    if "Name" in df.columns:
        df["Title"] = df["Name"].map(_extract_title)
    else:
        df["Title"] = "Unknown"

    # HasCabin + CabinDeck
    if "Cabin" in df.columns:
        df["HasCabin"] = df["Cabin"].notna().astype(int)
        df["CabinDeck"] = df["Cabin"].astype(str).str[0].where(df["Cabin"].notna(), "Unknown")
    else:
        df["HasCabin"] = 0
        df["CabinDeck"] = "Unknown"

    # TicketGroupSize (count how many rows share the same Ticket)
    # Note: This uses dataset-wide knowledge; for Titanic it's fine because it's manifest-like data.
    if "Ticket" in df.columns:
        ticket_counts = df["Ticket"].astype(str).value_counts(dropna=False)
        df["TicketGroupSize"] = df["Ticket"].astype(str).map(ticket_counts).fillna(1).astype(int)
    else:
        df["TicketGroupSize"] = 1

    # Fare per person proxy
    if "Fare" in df.columns:
        denom = df["TicketGroupSize"].replace(0, 1)
        df["FarePerPerson"] = df["Fare"] / denom
    else:
        df["FarePerPerson"] = np.nan

    # Age bucket (optional non-linearity)
    if "Age" in df.columns:
        df["AgeBucket"] = pd.cut(
            df["Age"],
            bins=[-np.inf, 12, 19, 64, np.inf],
            labels=["Child", "Teen", "Adult", "Senior"]
        ).astype(object)
    else:
        df["AgeBucket"] = "Unknown"

    return df

def get_feature_columns(df: pd.DataFrame, feature_set: str) -> Tuple[List[str], List[str]]:
    """
    Returns (numeric_features, categorical_features)
    """
    feature_set = feature_set.lower().strip()

    #Baseline feature sets:
    baseline_numeric = ["Age", "Fare"]
    baseline_categorical = ["Sex", "Pclass", "Embarked"]

    if feature_set == "baseline":
        num = [c for c in baseline_numeric if c in df.columns]
        cat = [c for c in baseline_categorical if c in df.columns]
        return num, cat

    #Enhanced feature sets:
    if feature_set == "enhanced":
        numeric = ["Age", "Fare", "FarePerPerson", "TicketGroupSize", "HasCabin"]
        categorical = ["Sex", "Pclass", "Embarked", "Title", "CabinDeck", "AgeBucket"]
        num = [c for c in numeric if c in df.columns]
        cat = [c for c in categorical if c in df.columns]
        return num, cat

    raise ValueError("feature_set must be one of: baseline, enhanced")

def build_xy(df: pd.DataFrame, feature_set: str) -> Tuple[pd.DataFrame, pd.Series, Dict[str, List[str]]]:
    """
    Builds X, y, and returns feature metadata.
    Ensures leakage columns are not included in X.
    """
    if "IsAlone" not in df.columns:
        raise ValueError("Target column IsAlone not found. Run add_target_is_alone first.")

    df = df.copy()
    numeric_features, categorical_features = get_feature_columns(df, feature_set)

    # Safety: exclude leakage columns if somehow included
    numeric_features = [c for c in numeric_features if c not in LEAKAGE_COLUMNS]
    categorical_features = [c for c in categorical_features if c not in LEAKAGE_COLUMNS]

    feature_cols = numeric_features + categorical_features
    X = df[feature_cols].copy()
    y = df["IsAlone"].astype(int).copy()

    meta = {"numeric_features": numeric_features, "categorical_features": categorical_features}
    return X, y, meta
