import os
import time
import logging

from prometheus_client import Gauge, Counter, start_http_server

from src.monitor import generate_drift_report
from src.database import get_connection


logging.basicConfig(level=logging.INFO)

INTERVAL = int(os.getenv("MONITOR_INTERVAL", "60"))
WINDOW_SIZE = int(os.getenv("MONITOR_WINDOW_SIZE", "100"))
DRIFT_THRESHOLD = 0.5


DRIFT_SHARE = Gauge(
    "credit_risk_drift_share",
    "Proportion of monitored features exhibiting drift"
)

DRIFT_DETECTED = Gauge(
    "credit_risk_drift_detected",
    "Dataset drift indicator"
)

DRIFTED_FEATURES = Gauge(
    "credit_risk_drifted_features",
    "Number of features exhibiting drift"
)

FEATURE_DRIFT_SCORE = Gauge(
    "credit_risk_feature_drift_score",
    "Individual feature drift score",
    ["feature"]
)

LAST_SUCCESS = Gauge(
    "credit_risk_monitor_last_success_timestamp_seconds",
    "Timestamp of last successful monitoring cycle"
)

MONITOR_SUCCESS = Gauge(
    "credit_risk_monitor_success",
    "Whether the latest monitoring cycle succeeded"
)

MONITOR_ERRORS = Counter(
    "credit_risk_monitor_errors_total",
    "Failed monitoring cycles"
)


def run_monitoring_cycle():
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM predictions"
            )
            count = cur.fetchone()[0]

    if count < WINDOW_SIZE:
        logging.info(
            "Waiting for sufficient predictions: %s/%s",
            count,
            WINDOW_SIZE
        )
        return

    results = generate_drift_report(
        name="automated",
        limit=WINDOW_SIZE
    )

    drift_summary = None

    for metric in results["metrics"]:
        name = metric.get(
            "metric_name",
            metric.get("metric_id", "")
        )

        value = metric.get("value")

        if name.startswith("DriftedColumnsCount"):
            drift_summary = value

        elif name.startswith("ValueDrift(column="):
            feature = name.split("column=", 1)[1].split(",")[0]

            FEATURE_DRIFT_SCORE.labels(
                feature=feature
            ).set(float(value))

    if drift_summary is None:
        raise ValueError("Drift summary missing from report")

    share = float(drift_summary["share"])
    count = int(drift_summary["count"])

    detected = int(share >= DRIFT_THRESHOLD)

    DRIFT_SHARE.set(share)
    DRIFTED_FEATURES.set(count)
    DRIFT_DETECTED.set(detected)

    LAST_SUCCESS.set(time.time())
    MONITOR_SUCCESS.set(1)

    logging.info(
        "Monitoring complete: %s drifted features, "
        "drift share %.2f%%, alert=%s",
        count,
        share * 100,
        detected
    )


if __name__ == "__main__":
    start_http_server(9101)

    logging.info("Monitoring metrics available on port 9101")

    while True:
        try:
            run_monitoring_cycle()

        except Exception:
            MONITOR_ERRORS.inc()
            MONITOR_SUCCESS.set(0)
            logging.exception("Monitoring cycle failed")

        time.sleep(INTERVAL)
