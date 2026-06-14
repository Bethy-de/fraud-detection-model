from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (auc, classification_report, confusion_matrix,
                             f1_score, precision_recall_curve)
from sklearn.base import clone

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def read_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def load_ecom_data(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return read_csv(Path(raw_dir) / "Fraud_Data.csv")


def load_ip_map(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return read_csv(Path(raw_dir) / "IpAddress_to_Country.csv")


def load_creditcard_data(raw_dir: Path = RAW_DIR) -> pd.DataFrame:
    return read_csv(Path(raw_dir) / "creditcard.csv")


def merge_ip_country(df: pd.DataFrame, df_ip: pd.DataFrame) -> pd.Series:
    df = df.copy()
    df_ip = df_ip.copy()

    df_ip = df_ip.sort_values("lower_bound_ip_address").reset_index(drop=True)
    df_ip["lower_bound_ip_address"] = df_ip["lower_bound_ip_address"].astype(int)
    df_ip["upper_bound_ip_address"] = df_ip["upper_bound_ip_address"].astype(int)

    df = df.sort_values("ip_address").reset_index()
    merged = pd.merge_asof(
        df,
        df_ip,
        left_on="ip_address",
        right_on="lower_bound_ip_address",
        direction="backward",
    )
    merged["country"] = np.where(
        merged["ip_address"] <= merged["upper_bound_ip_address"],
        merged["country"],
        "Unknown",
    )
    merged = merged.sort_values("index")
    return merged["country"].reset_index(drop=True)


def clean_ecom_data(df: pd.DataFrame, df_ip: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(inplace=True)

    df["signup_time"] = pd.to_datetime(df["signup_time"], errors="coerce")
    df["purchase_time"] = pd.to_datetime(df["purchase_time"], errors="coerce")
    df = df.dropna(subset=["user_id", "signup_time", "purchase_time", "purchase_value", "ip_address", "class"])

    df["ip_address"] = df["ip_address"].astype(int)
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["purchase_value"] = pd.to_numeric(df["purchase_value"], errors="coerce")

    df["country"] = merge_ip_country(df, df_ip)
    df["source"] = df["source"].fillna("Unknown")
    df["browser"] = df["browser"].fillna("Unknown")
    df["sex"] = df["sex"].fillna("Unknown")
    df["country"] = df["country"].fillna("Unknown")

    df["time_since_signup_hours"] = (
        df["purchase_time"] - df["signup_time"]
    ).dt.total_seconds() / 3600.0
    df = df[df["time_since_signup_hours"] >= 0]

    df["purchase_hour"] = df["purchase_time"].dt.hour
    df["day_of_week"] = df["purchase_time"].dt.dayofweek
    df["is_new_user"] = (df["time_since_signup_hours"] < 24).astype(int)
    df["high_value_purchase"] = (
        df["purchase_value"] > df["purchase_value"].quantile(0.90)
    ).astype(int)

    df["user_tx_count"] = df.groupby("user_id")["user_id"].transform("count")
    df["user_avg_value"] = df.groupby("user_id")["purchase_value"].transform("mean")
    df["user_max_value"] = df.groupby("user_id")["purchase_value"].transform("max")
    df["device_user_count"] = df.groupby("device_id")["user_id"].transform("nunique")

    df = df.sort_values(["user_id", "purchase_time"]).copy()
    velocity_series: List[pd.Series] = []
    for _, group in df.groupby("user_id", sort=False):
        count_7d = (
            group.set_index("purchase_time")["user_id"].rolling("7D").count()
        )
        count_7d.index = group.index
        velocity_series.append(count_7d)

    if velocity_series:
        df["user_tx_count_7d"] = pd.concat(velocity_series).sort_index()
    else:
        df["user_tx_count_7d"] = 0
    df["user_tx_velocity"] = df["user_tx_count_7d"] / 7.0

    df["age"] = df["age"].fillna(df["age"].median())
    df["purchase_value"] = df["purchase_value"].fillna(df["purchase_value"].median())
    df["user_tx_velocity"] = df["user_tx_velocity"].fillna(0)

    keep_columns = [
        "user_id",
        "device_id",
        "source",
        "browser",
        "sex",
        "age",
        "purchase_value",
        "ip_address",
        "country",
        "purchase_hour",
        "day_of_week",
        "time_since_signup_hours",
        "user_tx_count",
        "user_avg_value",
        "user_max_value",
        "user_tx_count_7d",
        "user_tx_velocity",
        "device_user_count",
        "high_value_purchase",
        "is_new_user",
        "class",
    ]
    return df.loc[:, keep_columns].reset_index(drop=True)


def clean_creditcard_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.drop_duplicates(inplace=True)
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].median())
    return df.reset_index(drop=True)


def build_ecom_preprocessor() -> ColumnTransformer:
    numeric_features = [
        "purchase_value",
        "age",
        "time_since_signup_hours",
        "user_tx_count",
        "user_avg_value",
        "user_max_value",
        "user_tx_count_7d",
        "user_tx_velocity",
        "device_user_count",
    ]
    categorical_features = [
        "source",
        "browser",
        "sex",
        "country",
        "purchase_hour",
        "day_of_week",
        "high_value_purchase",
        "is_new_user",
    ]

    return ColumnTransformer(
        [
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def build_creditcard_preprocessor() -> Pipeline:
    return Pipeline([("scaler", StandardScaler())])


def split_and_resample(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Dict[str, pd.DataFrame]:
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    smote = SMOTE(random_state=random_state)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_res": X_train_res,
        "y_train_res": y_train_res,
        "train_distribution": y_train.value_counts(normalize=True).to_dict(),
        "resampled_distribution": y_train_res.value_counts(normalize=True).to_dict(),
    }


def evaluate_classification(
    model, X_test: pd.DataFrame, y_test: pd.Series
) -> Dict[str, object]:
    y_scores = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    precision, recall, _ = precision_recall_curve(y_test, y_scores)
    return {
        "auc_pr": auc(recall, precision),
        "f1_score": f1_score(y_test, y_pred),
        "confusion_matrix": confusion_matrix(y_test, y_pred),
        "classification_report": classification_report(y_test, y_pred, digits=4),
    }


def cross_validate_classifier(
    model,
    preprocessor,
    X: pd.DataFrame,
    y: pd.Series,
    cv: int = 5,
    random_state: int = 42,
) -> Dict[str, object]:
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)
    metrics: List[Dict[str, float]] = []

    for train_idx, test_idx in skf.split(X, y):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        X_train_trans = preprocessor.fit_transform(X_train)
        X_test_trans = preprocessor.transform(X_test)

        X_train_res, y_train_res = SMOTE(random_state=random_state).fit_resample(
            X_train_trans, y_train
        )

        current_model = clone(model)
        current_model.fit(X_train_res, y_train_res)

        results = evaluate_classification(current_model, X_test_trans, y_test)
        metrics.append(results)

    return {
        "mean_auc_pr": np.mean([m["auc_pr"] for m in metrics]),
        "std_auc_pr": np.std([m["auc_pr"] for m in metrics]),
        "mean_f1": np.mean([m["f1_score"] for m in metrics]),
        "std_f1": np.std([m["f1_score"] for m in metrics]),
        "folds": metrics,
    }


def save_dataframe(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
