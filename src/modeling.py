from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer

from .data_pipeline import (
    build_creditcard_preprocessor,
    build_ecom_preprocessor,
    evaluate_classification,
    split_and_resample,
)


def create_logistic_pipeline(is_creditcard: bool = False) -> Pipeline:
    preprocessor = (
        build_creditcard_preprocessor()
        if is_creditcard
        else build_ecom_preprocessor()
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                LogisticRegression(
                    solver="liblinear",
                    class_weight="balanced",
                    random_state=42,
                    max_iter=1000,
                ),
            ),
        ]
    )


def create_random_forest_pipeline(is_creditcard: bool = False) -> Pipeline:
    preprocessor = (
        build_creditcard_preprocessor()
        if is_creditcard
        else build_ecom_preprocessor()
    )
    return Pipeline(
        [
            ("preprocessor", preprocessor),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=12,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def fit_classifier(
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    resample: bool = True,
) -> Pipeline:
    if resample:
        data = split_and_resample(X_train, y_train)
        X_train_fit, y_train_fit = data["X_train_res"], data["y_train_res"]
    else:
        X_train_fit, y_train_fit = X_train, y_train

    pipeline.fit(X_train_fit, y_train_fit)
    return pipeline


def evaluate_pipeline(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, object]:
    X_test_trans = pipeline.named_steps["preprocessor"].transform(X_test)
    classifier = pipeline.named_steps["model"]
    return evaluate_classification(classifier, X_test_trans, y_test)


def compare_models(
    results: Dict[str, Dict[str, object]]
) -> pd.DataFrame:
    rows = []
    for model_name, metric in results.items():
        rows.append(
            {
                "model": model_name,
                "auc_pr": metric.get("auc_pr", None),
                "f1_score": metric.get("f1_score", None),
            }
        )
    return pd.DataFrame(rows).sort_values(by="auc_pr", ascending=False)
