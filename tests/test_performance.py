import subprocess
import uuid

import pytest

from src.database import get_connection, store_monitoring_metrics

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "scenario",
    [
        "valid",
        "empty",
        "unlabeled",
        "insufficient",
        "single_class",
        "mixed_versions"
    ]
)
def test_classification_performance(scenario):
    code = """
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src import performance

scenario = sys.argv[1]

rows = [
    {
        "prediction_id": 100 - i,
        "model_version": "1",
        "actual_default": i % 2,
        "prediction": i % 2,
        "default_probability": 0.9 if i % 2 else 0.1
    }
    for i in range(40)
]

window = pd.DataFrame(rows)

if scenario == "empty":
    window = window.iloc[:0]

elif scenario == "unlabeled":
    window["actual_default"] = None

elif scenario == "insufficient":
    window = window.iloc[:10]

elif scenario == "single_class":
    window["actual_default"] = 0

elif scenario == "mixed_versions":
    window.loc[:19, "model_version"] = "2"
    window.loc[20:, "prediction"] = (
        1 - window.loc[20:, "actual_default"]
    )

with tempfile.TemporaryDirectory() as directory:
    with patch.object(
        performance,
        "load_performance_data",
        return_value=window
    ), patch.object(
        performance,
        "REPORT_DIR",
        Path(directory)
    ):
        result = performance.generate_performance_report(
            name="test"
        )

    if scenario in (
        "empty",
        "unlabeled",
        "insufficient",
        "single_class"
    ):
        assert result is None
        assert not list(Path(directory).iterdir())

    else:
        assert result is not None

        metrics = {
            metric.get(
                "metric_name",
                metric.get("metric_id", "")
            ).split("(", 1)[0]: metric["value"]
            for metric in result["results"]["metrics"]
        }

        expected = {
            "Accuracy",
            "Precision",
            "Recall",
            "F1Score",
            "RocAuc",
            "LogLoss"
        }

        assert expected.issubset(metrics)

        for name in expected - {"LogLoss"}:
            assert abs(metrics[name] - 1.0) < 1e-6

        assert 0 < metrics["LogLoss"] < 0.2

        assert (
            Path(directory) / "test_performance.html"
        ).is_file()

        assert (
            Path(directory) / "test_performance.json"
        ).is_file()

        if scenario == "mixed_versions":
            assert result["model_version"] == "2"
            assert result["sample_size"] == 20
        else:
            assert result["sample_size"] == 40

print("Performance test passed:", scenario)
"""

    result = subprocess.run(
        [
            "docker", "compose", "run",
            "--rm", "-T", "--no-deps",
            "monitor", "python", "-c",
            code, scenario
        ],
        check=False,
        capture_output=True,
        text=True,
        timeout=180
    )

    assert result.returncode == 0, (
        result.stdout + result.stderr
    )


def test_monitoring_metrics_persistence():
    metric_name = f"test_accuracy_{uuid.uuid4().hex}"

    try:
        store_monitoring_metrics(
            report_type="performance",
            sample_size=40,
            metrics=[
                (metric_name, 0.85, None)
            ],
            model_version="test",
            start_id=100,
            end_id=139
        )

        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                SELECT report_type,
                       sample_size,
                       metric_value,
                       model_version,
                       window_start_id,
                       window_end_id
                FROM monitoring_metrics
                WHERE metric_name = %s
                """,
                (metric_name,)
            )

            row = cur.fetchone()

        assert row is not None
        assert row[0] == "performance"
        assert row[1] == 40
        assert row[2] == pytest.approx(0.85)
        assert row[3] == "test"
        assert row[4] == 100
        assert row[5] == 139

    finally:
        with get_connection() as conn, conn.cursor() as cur:
            cur.execute(
                """
                DELETE FROM monitoring_metrics
                WHERE metric_name = %s
                """,
                (metric_name,)
            )
