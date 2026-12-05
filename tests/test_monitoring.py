import subprocess

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "mode,expected_drift",
    [
        ("normal", False),
        ("drift", True)
    ]
)
@pytest.mark.parametrize("seed", [42, 123, 456])
def test_data_drift_detection(mode, expected_drift, seed):
    code = """
import sys
import numpy as np

from evidently import Report
from evidently.presets import DataDriftPreset
from src.data import load_data, prepare_data, split_data

mode = sys.argv[1]
expected_drift = sys.argv[2] == "True"
seed = int(sys.argv[3])

X, y = prepare_data(load_data())
reference, _, test, _, _, _ = split_data(X, y)

rng = np.random.default_rng(seed)
indices = rng.integers(0, len(test), size=500)
current = test.iloc[indices].copy().reset_index(drop=True)

if mode == "drift":
    current["LIMIT_BAL"] = (
        current["LIMIT_BAL"] * 0.6
    ).astype(int).clip(lower=10000)

    for column in [
        "PAY_0", "PAY_2", "PAY_3",
        "PAY_4", "PAY_5", "PAY_6"
    ]:
        current[column] = (
            current[column] + 2
        ).clip(upper=8)

    for i in range(1, 7):
        column = f"PAY_AMT{i}"
        current[column] = (
            current[column] * 0.4
        ).astype(int)

snapshot = Report([DataDriftPreset()]).run(
    reference_data=reference.reset_index(drop=True),
    current_data=current
)

results = snapshot.dict()

summary = next(
    metric["value"]
    for metric in results["metrics"]
    if metric.get(
        "metric_name",
        metric.get("metric_id", "")
    ).startswith("DriftedColumnsCount")
)

share = float(summary["share"])
detected = share >= 0.5

print("Mode:", mode)
print("Drift share:", share)
print("Drift detected:", detected)

assert detected == expected_drift
"""

    result = subprocess.run(
        [
            "docker", "compose", "run",
            "--rm", "-T", "--no-deps",
            "monitor", "python", "-c",
            code, mode, str(expected_drift), str(seed)
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180
    )

    assert result.returncode == 0, (
        result.stdout + result.stderr
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:9090/-/ready",
        "http://127.0.0.1:3000/api/health",
        "http://127.0.0.1:9101/metrics"
    ]
)
def test_monitoring_service_availability(url):
    import requests

    response = requests.get(url, timeout=10)
    assert response.status_code == 200
