import argparse
import json
from pathlib import Path

import pandas as pd

from evidently import Report
from evidently.presets import DataDriftPreset

from src.data import load_data, prepare_data, split_data
from src.database import get_connection


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = PROJECT_ROOT / "reports"


def load_reference_data():
    df = load_data()
    X, y = prepare_data(df)

    X_train, _, _, _, _, _ = split_data(X, y)

    return X_train.reset_index(drop=True)


def load_current_data(limit=100, start_id=None, end_id=None):
    with get_connection() as conn:
        with conn.cursor() as cur:

            if start_id is not None and end_id is not None:
                cur.execute(
                    """
                    SELECT input_features
                    FROM predictions
                    WHERE prediction_id BETWEEN %s AND %s
                    ORDER BY prediction_id
                    """,
                    (start_id, end_id)
                )

            else:
                cur.execute(
                    """
                    SELECT input_features
                    FROM predictions
                    ORDER BY prediction_id DESC
                    LIMIT %s
                    """,
                    (limit,)
                )

            rows = cur.fetchall()

    if not rows:
        raise ValueError("No prediction records found")

    return pd.DataFrame([row[0] for row in rows])


def generate_drift_report(
    name="latest",
    limit=100,
    start_id=None,
    end_id=None
):
    reference = load_reference_data()

    current = load_current_data(
        limit=limit,
        start_id=start_id,
        end_id=end_id
    )

    current = current[reference.columns]
    current = current.astype(reference.dtypes.to_dict())

    print("Reference observations:", len(reference))
    print("Current observations:", len(current))
    print("Features monitored:", len(reference.columns))

    report = Report([
        DataDriftPreset()
    ])

    snapshot = report.run(
        reference_data=reference,
        current_data=current
    )

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    html_path = REPORT_DIR / f"{name}_drift.html"
    json_path = REPORT_DIR / f"{name}_drift.json"

    snapshot.save_html(str(html_path))

    results = snapshot.dict()

    with open(json_path, "w") as file:
        json.dump(results, file, indent=2, default=str)

    print("\nDrift report generated")
    print("HTML report:", html_path)
    print("JSON report:", json_path)

    for metric in results.get("metrics", []):
        print(
            metric.get("metric_name", metric.get("metric_id")),
            metric.get("value")
        )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--name", default="latest")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--start-id", type=int)
    parser.add_argument("--end-id", type=int)

    args = parser.parse_args()

    if (args.start_id is None) != (args.end_id is None):
        parser.error("Both start-id and end-id are required")

    if args.limit <= 0:
        parser.error("Limit must be positive")

    generate_drift_report(
        name=args.name,
        limit=args.limit,
        start_id=args.start_id,
        end_id=args.end_id
    )
