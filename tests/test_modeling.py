import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.data_pipeline import build_creditcard_preprocessor, evaluate_classification
from src.modeling import create_logistic_pipeline


def test_creditcard_preprocessor_scales_features():
    df = pd.DataFrame(
        {
            "Time": [0.0, 1.0, 2.0],
            "V1": [0.1, -0.2, 0.3],
            "Amount": [100.0, 50.0, 200.0],
        }
    )
    pipeline = build_creditcard_preprocessor()
    transformed = pipeline.fit_transform(df)
    assert transformed.shape == (3, 3)
    assert np.allclose(np.mean(transformed, axis=0), 0, atol=1e-7)


def test_evaluate_classification_computes_metrics():
    classifier = LogisticRegression(solver="liblinear", random_state=42)
    X = pd.DataFrame({"x1": [0, 1, 2, 3], "x2": [1, 0, 1, 0]})
    y = np.array([0, 0, 1, 1])
    classifier.fit(X, y)
    results = evaluate_classification(classifier, X, pd.Series(y))
    assert "auc_pr" in results
    assert "f1_score" in results
    assert results["confusion_matrix"].shape == (2, 2)
    assert "classification_report" in results
