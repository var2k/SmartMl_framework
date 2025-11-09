# smartml/utils.py
import pandas as pd

def infer_task(y: pd.Series) -> str:
    if y.dtype.name in ("object", "category", "bool"):
        return "classification"
    # if integer with few unique values -> classification
    if pd.api.types.is_integer_dtype(y) and y.nunique() <= 20:
        return "classification"
    return "regression"
