import os

import mlflow
import mlflow.sklearn
import numpy as np
import pytest

from sklearn.metrics import accuracy_score, roc_auc_score
from src.data import load_data, prepare_data, split_data


pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def champion():
    mlflow.set_tracking_uri(
        os.getenv(
            "MLFLOW_TRACKING_URI",
            "http://127.0.0.1:5001"
        )
    )

    return mlflow.sklearn.load_model(
        "models:/credit-risk-model@champion"
    )


@pytest.fixture(scope="module")
def validation_data():
    X, y = prepare_data(load_data())
    _, X_val, _, _, y_val, _ = split_data(X, y)

    return X_val, y_val


def test_model_feature_count(champion):
    assert champion.n_features_in_ == 19


def test_model_beats_baseline(champion, validation_data):
    X_val, y_val = validation_data

    predictions = champion.predict(X_val)
    probabilities = champion.predict_proba(X_val)[:, 1]

    baseline_accuracy = y_val.value_counts(
        normalize=True
    ).max()

    assert accuracy_score(
        y_val, predictions
    ) > baseline_accuracy

    assert roc_auc_score(
        y_val, probabilities
    ) > 0.5


def test_probability_bounds(champion, validation_data):
    X_val, _ = validation_data

    probabilities = champion.predict_proba(
        X_val.head(100)
    )

    assert np.isfinite(probabilities).all()
    assert (probabilities >= 0).all()
    assert (probabilities <= 1).all()

    assert np.allclose(
        probabilities.sum(axis=1), 1
    )


def test_binary_predictions(champion, validation_data):
    X_val, _ = validation_data

    predictions = champion.predict(X_val.head(100))

    assert set(predictions).issubset({0, 1})


def test_deterministic_predictions(champion, validation_data):
    X_val, _ = validation_data

    first = champion.predict_proba(X_val.head(20))
    second = champion.predict_proba(X_val.head(20))

    assert np.allclose(first, second)
