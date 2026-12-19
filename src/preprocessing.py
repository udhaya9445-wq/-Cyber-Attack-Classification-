import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


def load_dataset(path):
    df = pd.read_csv(path, low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def clean_dataframe(df, target):
    data = df.copy()
    data.columns = data.columns.str.strip()
    data = data.replace([np.inf, -np.inf], np.nan)
    data = data.drop_duplicates().reset_index(drop=True)
    if target not in data.columns:
        raise ValueError(f"Target column '{target}' not found")
    data = data.dropna(subset=[target])
    for col in data.columns:
        if col != target:
            data[col] = pd.to_numeric(data[col], errors="coerce")
    return data


def dataset_report(df, target):
    return {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "duplicates": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "class_counts": df[target].value_counts(dropna=False).to_dict(),
    }


def align_features(df, feature_names):
    data = df.copy()
    data.columns = data.columns.str.strip()
    extra = [c for c in data.columns if c not in feature_names]
    if extra:
        data = data.drop(columns=extra)
    for col in feature_names:
        if col not in data.columns:
            data[col] = np.nan
    return data[feature_names].apply(pd.to_numeric, errors="coerce")
