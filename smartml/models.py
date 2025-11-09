# smartml/models.py
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.base import BaseEstimator
from typing import Any

def get_model_pipeline(name: str, preprocessor, task: str, random_state: int = 42) -> Pipeline:
    name = name.lower()
    if task == "classification":
        if name == "logistic":
            model = LogisticRegression(max_iter=1000, random_state=random_state)
        elif name == "rf":
            model = RandomForestClassifier(n_estimators=100, random_state=random_state)
        else:
            raise ValueError(f"Unknown model '{name}' for classification")
    else:
        if name == "linear":
            model = LinearRegression()
        elif name == "rf":
            model = RandomForestRegressor(n_estimators=100, random_state=random_state)
        else:
            raise ValueError(f"Unknown model '{name}' for regression")

    return Pipeline([("pre", preprocessor), ("model", model)])
