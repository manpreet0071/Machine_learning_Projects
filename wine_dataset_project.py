"""
wine_model.py
-------------
Single source of truth for loading the wine data and training the three
classifiers (AdaBoost, Gradient Boosting, XGBoost).

Both `wine_app.py` (Streamlit frontend) and `wine_dataset_project.ipynb`
(notebook / EDA) import this module, so the frontend and the notebook are
always using the exact same data split, features, and trained models —
whichever one you run.
"""

import pandas as pd
import numpy as np

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from xgboost import XGBClassifier

RANDOM_STATE = 42

CLASS_NAMES = {0: "Red Wine", 1: "Blue Wine", 2: "Black Wine"}
CLASS_COLORS = {0: "#8B0000", 1: "#1E3A8A", 2: "#111111"}


def load_data():
    """Return (df, X, y, feature_names) for the wine dataset."""
    data = load_wine()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    df["species"] = data.target
    df["species_name"] = df["species"].map(CLASS_NAMES)
    return df, data.data, data.target, data.feature_names


def get_feature_stats(X, feature_names):
    """Return a describe()-style table (min/max/mean/etc) per feature."""
    df = pd.DataFrame(X, columns=feature_names)
    return df.describe().T


def split_data(X, y, test_size=0.2):
    return train_test_split(X, y, test_size=test_size, random_state=RANDOM_STATE)


def train_all_models(X_train, y_train):
    """Train and return a dict of {model_name: fitted_model}."""
    models = {}

    ada = AdaBoostClassifier(n_estimators=100, learning_rate=0.5, random_state=RANDOM_STATE)
    ada.fit(X_train, y_train)
    models["AdaBoost"] = ada

    grad = GradientBoostingClassifier(n_estimators=150, learning_rate=0.1, random_state=RANDOM_STATE)
    grad.fit(X_train, y_train)
    models["Gradient Boosting"] = grad

    xgb = XGBClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=4,
        random_state=RANDOM_STATE, eval_metric="mlogloss",
    )
    xgb.fit(X_train, y_train)
    models["XGBoost"] = xgb

    return models


def evaluate_models(models, X_test, y_test):
    """Return a metrics DataFrame (Accuracy/Precision/Recall) for each model."""
    rows = []
    for name, model in models.items():
        y_pred = model.predict(X_test)
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred, average="weighted"),
            "Recall": recall_score(y_test, y_pred, average="weighted"),
            "F1": f1_score(y_test, y_pred, average="weighted"),
        })
    return pd.DataFrame(rows)


def get_report_and_matrix(model, X_test, y_test):
    """Return (classification_report_str, confusion_matrix_array) for a model."""
    y_pred = model.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=list(CLASS_NAMES.values()))
    cm = confusion_matrix(y_test, y_pred)
    return report, cm


def train_pipeline():
    """
    Convenience one-call pipeline: load data, split, train all models,
    evaluate. Returns everything the frontend or notebook needs.
    """
    df, X, y, feature_names = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    models = train_all_models(X_train, y_train)
    metrics = evaluate_models(models, X_test, y_test)
    stats = get_feature_stats(X, feature_names)
    return {
        "df": df,
        "feature_names": feature_names,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "models": models,
        "metrics": metrics,
        "stats": stats,
    }


def predict_single(model, feature_values: dict, feature_names):
    """
    feature_values: dict mapping feature_name -> value (as entered by a user)
    Returns (predicted_class_index, predicted_class_name, probabilities|None)
    """
    sample = np.array([[feature_values[f] for f in feature_names]])
    prediction = int(model.predict(sample)[0])
    proba = model.predict_proba(sample)[0] if hasattr(model, "predict_proba") else None
    return prediction, CLASS_NAMES.get(prediction, f"Class {prediction}"), proba
