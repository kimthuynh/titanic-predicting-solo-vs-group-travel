import pandas as pd

def load_titanic_csv(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    return df

def add_target_is_alone(df: pd.DataFrame) -> pd.DataFrame:
    """
    IsAlone = 1 if SibSp + Parch == 0 else 0
    
    """
    if "sibsp" not in df.columns or "Parch" not in df.columns:
        raise ValueError("Expected columns sibsp and Parch to define IsAlone target.")
    df = df.copy()
    df["IsAlone"] = ((df["sibsp"].fillna(0) + df["Parch"].fillna(0)) == 0).astype(int)
    return df

#print(df.info())