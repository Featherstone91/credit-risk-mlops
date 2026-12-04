import argparse
import json
from pathlib import Path

import pandas as pd
from evidently import BinaryClassification, DataDefinition, Dataset, Report
from evidently.metrics import Accuracy, F1Score, LogLoss, Precision, Recall, RocAuc

from src.database import get_connection

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"


def load_performance_data(
    limit=100,
    start_id=None,
    end_id=None
):
    with get_connection() as conn, conn.cursor() as cur:
        if start_id is not None and end_id is not None:
            cur.execute(
                """
                SELECT prediction_id, model_version,
                       actual_default, prediction,
                       default_probability
                FROM predictions
                WHERE prediction_id BETWEEN %s AND %s
                ORDER BY prediction_id DESC
                """,
                (start_id, end_id)
            )
        else:
            cur.execute(
                """
                SELECT prediction_id, model_version,
                       actual_default, prediction,
                       default_probability
                FROM predictions
                ORDER BY prediction_id DESC
                LIMIT %s
                """,
                (limit,)
            )

        rows = cur.fetchall()

    return pd.DataFrame(
        rows,
        columns=[
            "prediction_id",
            "model_version",
            "actual_default",
            "prediction",
            "default_probability"
        ]
    )


def generate_performance_report(
    name="latest",
    limit=100,
    start_id=None,
    end_id=None
):
    window = load_performance_data(
        limit=limit,
        start_id=start_id,
        end_id=end_id
    )

    if window.empty:
        print("No predictions available")
        return None

    model_version = str(window.iloc[0]["model_version"])

    current = window[
        window["actual_default"].notna()
        & (window["model_version"] == model_version)
    ].copy()

    print("Monitoring window:", len(window))
    print("Labeled observations:", len(current))
    print("Model version:", model_version)

    if len(current) < 20:
        print("Insufficient labeled observations")
        return None

    if current["actual_default"].nunique() < 2:
        print("Both outcome classes are required")
        return None

    current["actual_default"] = (
        current["actual_default"].astype(int).astype(str)
    )

    current["prediction"] = (
        current["prediction"].astype(int).astype(str)
    )

    definition = DataDefinition(
        classification=[
            BinaryClassification(
                target="actual_default",
                prediction_labels="prediction",
                prediction_probas="default_probability",
                pos_label="1"
            )
        ]
    )

    dataset = Dataset.from_pandas(
        current[
            [
                "actual_default",
                "prediction",
                "default_probability"
            ]
        ],
        data_definition=definition
    )

    report = Report([
        Accuracy(),
        Precision(),
        Recall(),
        F1Score(),
        RocAuc(),
        LogLoss()
    ])

    snapshot = report.run(current_data=dataset)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    html_path = REPORT_DIR / f"{name}_performance.html"
    json_path = REPORT_DIR / f"{name}_performance.json"

    snapshot.save_html(str(html_path))

    results = snapshot.dict()

    with open(json_path, "w") as file:
        json.dump(results, file, indent=2, default=str)

    print("\nClassification performance report")

    for metric in results.get("metrics", []):
        print(
            metric.get("metric_name", metric.get("metric_id")),
            metric.get("value")
        )

    print("\nHTML report:", html_path)
    print("JSON report:", json_path)

    return {
        "model_version": model_version,
        "sample_size": len(current),
        "window_size": len(window),
        "results": results
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="latest")
    parser.add_argument("--limit", type=int, default=100)

    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("Limit must be positive")

    generate_performance_report(
        name=args.name,
        limit=args.limit
    )
