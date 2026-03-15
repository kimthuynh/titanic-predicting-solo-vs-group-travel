import pandas as pd
from sklearn.model_selection import train_test_split
from typing import Tuple

def split_train_val_test_future(
    df: pd.DataFrame,
    target_col: str,
    random_state: int,
    future_holdout_size: float,
    val_size: float,
    test_size: float
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Returns train_df, val_df, test_df, future_df

    Process:
    1) Future holdout data: Split from full data (stratified)
    2) Split remaining into temp_train and test (stratified) - test_df is 15% of the remaining
    3) Split temp_train into train and val (stratified) - val_df is 15% of the remaining
    """
    if target_col not in df.columns:
        raise ValueError(f"target_col={target_col} not in df columns")

    df = df.copy()

    # 1) future holdout: 10% of the dataset
    remain_df, future_df = train_test_split(
        df,
        test_size=future_holdout_size,
        stratify=df[target_col],
        random_state=random_state,
    )

    # 2) test set from remaining (15% of the remaining)
    temp_train_df, test_df = train_test_split(
        remain_df,
        test_size=test_size,
        stratify=remain_df[target_col],
        random_state=random_state,
    )

    # 3) val set from temp train: (15% of the remaining)
    # val_size is defined relative to remaining after future split; here we interpret it as a fraction of temp_train.
    # To preserve the intended overall ratio, use val_size_adjusted = val_size / (1 - test_size)
    val_size_adjusted = val_size / (1.0 - test_size)
    train_df, val_df = train_test_split(
        temp_train_df,
        test_size=val_size_adjusted,
        stratify=temp_train_df[target_col],
        random_state=random_state,
    )

    return train_df, val_df, test_df, future_df