import pandas as pd
import numpy as np
from sklearn.datasets import load_iris, load_diabetes, load_breast_cancer, load_wine

SAMPLES = {
    "Iris": (load_iris, "classification"),
    "Breast Cancer": (load_breast_cancer, "classification"),
    "Wine": (load_wine, "classification"),
    "Diabetes": (load_diabetes, "regression"),
}

def load_sample(name):
    loader, task = SAMPLES[name]
    bunch = loader(as_frame=True)
    df = bunch.data.copy()
    df["target"] = bunch.target
    return df, task, bunch

def dataset_profile(df):
    return {
        "rows": int(df.shape[0]), "columns": int(df.shape[1]),
        "missing": int(df.isna().sum().sum()), "duplicates": int(df.duplicated().sum()),
        "numeric": int(len(df.select_dtypes(include=np.number).columns)),
        "categorical": int(len(df.select_dtypes(exclude=np.number).columns)),
    }

def infer_task(y):
    if y.dtype == 'object' or str(y.dtype).startswith('category') or y.nunique() <= 12:
        return 'classification'
    return 'regression'
