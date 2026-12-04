import os

import psycopg
from psycopg.types.json import Jsonb


def get_connection():
    return psycopg.connect(
        host=os.getenv("DB_HOST", "127.0.0.1"),
        port=os.getenv("DB_PORT", "5432"),
        dbname=os.getenv("DB_NAME", "creditrisk"),
        user=os.getenv("DB_USER", "creditrisk"),
        password=os.environ["DB_PASSWORD"],
        connect_timeout=5
    )


def log_prediction(
    model_name,
    model_version,
    input_features,
    prediction,
    default_probability,
    latency_ms
):
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
                INSERT INTO predictions (
                    model_name,
                    model_version,
                    input_features,
                    prediction,
                    default_probability,
                    latency_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                RETURNING prediction_id
                """,
            (
                model_name,
                str(model_version),
                Jsonb(input_features),
                int(prediction),
                float(default_probability),
                float(latency_ms)
            )
        )

        return cur.fetchone()[0]


def test_connection():
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute("SELECT current_database()")
        database = cur.fetchone()[0]
        print(f"Connected to PostgreSQL: {database}")



def record_outcome(prediction_id, actual_default, source):
    if actual_default not in (0, 1):
        raise ValueError("Actual outcome must be binary")

    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            UPDATE predictions
            SET actual_default = %s,
                outcome_source = %s
            WHERE prediction_id = %s
              AND actual_default IS NULL
            """,
            (int(actual_default), source, prediction_id)
        )

        if cur.rowcount != 1:
            raise ValueError("Prediction missing or outcome already recorded")


def store_monitoring_metrics(
    report_type,
    sample_size,
    metrics,
    model_version=None,
    start_id=None,
    end_id=None
):
    rows = [
        (
            report_type,
            model_version,
            sample_size,
            name,
            float(value),
            feature,
            start_id,
            end_id
        )
        for name, value, feature in metrics
    ]

    with get_connection() as conn, conn.cursor() as cur:
        cur.executemany(
            """
            INSERT INTO monitoring_metrics (
                report_type,
                model_version,
                sample_size,
                metric_name,
                metric_value,
                feature_name,
                window_start_id,
                window_end_id
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
            """,
            rows
        )


if __name__ == "__main__":
    test_connection()
