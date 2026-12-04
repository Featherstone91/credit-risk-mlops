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
    with get_connection() as conn:
        with conn.cursor() as cur:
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
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute("SELECT current_database()")
            database = cur.fetchone()[0]
            print(f"Connected to PostgreSQL: {database}")


if __name__ == "__main__":
    test_connection()
