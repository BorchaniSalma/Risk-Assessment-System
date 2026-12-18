"""
Risk Assessment System

Shared data preparation, used by ingestion, training, scoring, diagnostics
and the API so that every step sees the same features.

Author : Salma Borchani
"""
import pandas as pd

TARGET_COLUMN = 'Exited'
DROPPED_COLUMNS = ['RowNumber', 'CustomerId', 'Surname', TARGET_COLUMN]

# Fixed category order for the known categorical features. Encoding by order
# of appearance would give a category a different code in each file.
CATEGORY_ORDER = {
    'Geography': ['France', 'Germany', 'Spain'],
    'Gender': ['Female', 'Male'],
}


def encode_categoricals(df):
    """
    Convert string columns to integer codes in a deterministic way.

    Known categorical columns use the fixed order in CATEGORY_ORDER (unknown
    values become -1). Any other string column is encoded in sorted order.

    Args:
        df (pd.DataFrame): Data to encode.

    Returns:
        pd.DataFrame: A copy of the data with string columns encoded.
    """
    result = df.copy()
    for column in result.select_dtypes(exclude=['number', 'bool']).columns:
        categories = CATEGORY_ORDER.get(
            column, sorted(result[column].dropna().unique()))
        mapping = {value: code for code, value in enumerate(categories)}
        result[column] = result[column].map(mapping).fillna(-1).astype(int)
    return result


def clean_dataset(df_list):
    """
    Concatenate DataFrames, remove duplicate rows and encode string columns.

    Args:
        df_list (list or pd.DataFrame): One DataFrame or a list of them.

    Returns:
        pd.DataFrame: The cleaned, encoded data.
    """
    if isinstance(df_list, pd.DataFrame):
        df_list = [df_list]
    result = pd.concat(df_list, ignore_index=True).drop_duplicates()
    return encode_categoricals(result)


def split_features_target(df):
    """
    Split cleaned data into model features and target.

    Args:
        df (pd.DataFrame): Cleaned data.

    Returns:
        tuple: (features DataFrame, target Series or None if absent).
    """
    features = df.drop(columns=[c for c in DROPPED_COLUMNS if c in df.columns])
    target = df[TARGET_COLUMN] if TARGET_COLUMN in df.columns else None
    return features, target
