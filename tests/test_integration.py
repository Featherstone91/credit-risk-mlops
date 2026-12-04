import os

import pytest
import requests

from src.database import get_connection


pytestmark = pytest.mark.integration

API_URL = os.getenv(
    "API_URL",
    "http://127.0.0.1:8000"
)


def customer(high_risk=False):
    payload = {
        "LIMIT_BAL": 50000 if high_risk else 300000
    }

    for column in [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]:
        payload[column] = 3 if high_risk else -1

    for i in range(1, 7):
        payload[f"BILL_AMT{i}"] = (
            49000 if high_risk else 10000
        )

        payload[f"PAY_AMT{i}"] = (
            500 if high_risk else 10000
        )

    return payload


def predict(payload):
    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=15
    )

    assert response.status_code == 200

    return response.json()


def test_api_health():
    response = requests.get(
        f"{API_URL}/health",
        timeout=10
    )

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_prediction_response():
    result = predict(customer())

    assert result["prediction"] in [0, 1]
    assert 0 <= result["default_probability"] <= 1
    assert result["prediction_id"] > 0
    assert result["latency_ms"] >= 0
    assert result["model_name"] == "credit-risk-model"


def test_sensible_prediction_behaviour():
    low = predict(customer(high_risk=False))
    high = predict(customer(high_risk=True))

    assert high["default_probability"] > low["default_probability"]

    assert low["prediction"] == 0
    assert high["prediction"] == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("LIMIT_BAL", -50000),
        ("PAY_0", 20),
        ("PAY_AMT1", -100),
        ("LIMIT_BAL", "invalid"),
        ("LIMIT_BAL", None)
    ]
)
def test_invalid_inputs(field, value):
    payload = customer()
    payload[field] = value

    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=10
    )

    assert response.status_code == 422


def test_missing_feature():
    payload = customer()
    del payload["LIMIT_BAL"]

    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=10
    )

    assert response.status_code == 422


def test_unexpected_feature():
    payload = customer()
    payload["UNKNOWN_FEATURE"] = 100

    response = requests.post(
        f"{API_URL}/predict",
        json=payload,
        timeout=10
    )

    assert response.status_code == 422


def test_database_prediction_logging():
    result = predict(customer())

    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT prediction,
                       default_probability,
                       model_version
                FROM predictions
                WHERE prediction_id = %s
                """,
                (result["prediction_id"],)
            )

            row = cur.fetchone()

    assert row is not None
    assert row[0] == result["prediction"]

    assert abs(
        row[1] - result["default_probability"]
    ) < 0.000001

    assert str(row[2]) == str(result["model_version"])


def test_prometheus_metrics():
    predict(customer())

    response = requests.get(
        f"{API_URL}/metrics",
        timeout=10
    )

    assert response.status_code == 200
    assert "credit_risk_predictions_total" in response.text
    assert "credit_risk_inference_duration_seconds" in response.text
