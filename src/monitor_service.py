import logging
import math
import os
import time

from prometheus_client import Counter, Gauge, start_http_server

from src.database import get_connection, store_monitoring_metrics
from src.monitor import generate_drift_report
from src.performance import generate_performance_report

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

INTERVAL = int(os.getenv("MONITOR_INTERVAL", "60"))
WINDOW_SIZE = int(os.getenv("MONITOR_WINDOW_SIZE", "500"))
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


PERFORMANCE_METRICS = Gauge(
    "credit_risk_model_performance",
    "Model classification performance",
    ["metric"]
)

PERFORMANCE_AVAILABLE = Gauge(
    "credit_risk_performance_available",
    "Whether classification performance can be calculated"
)

LABELED_PREDICTIONS = Gauge(
    "credit_risk_labeled_predictions",
    "Number of labeled predictions in the monitoring window"
)

LABEL_COVERAGE = Gauge(
    "credit_risk_label_coverage",
    "Proportion of predictions with observed outcomes"
)

METRIC_NAMES = {
    "Accuracy": "accuracy",
    "Precision": "precision",
    "Recall": "recall",
    "F1Score": "f1_score",
    "RocAuc": "roc_auc",
    "LogLoss": "log_loss"
}


def run_monitoring_cycle():
    with get_connection() as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT prediction_id, actual_default
            FROM predictions
            ORDER BY prediction_id DESC
            LIMIT %s
            """,
            (WINDOW_SIZE,)
        )

        rows = cur.fetchall()

    window_count = len(rows)

    if window_count < WINDOW_SIZE:
        logger.info(
            "Waiting for sufficient predictions: %s/%s",
            window_count,
            WINDOW_SIZE
        )
        return

    start_id = rows[-1][0]
    end_id = rows[0][0]

    labeled_count = sum(
        row[1] is not None for row in rows
    )

    coverage = labeled_count / window_count

    results = generate_drift_report(
        name="automated",
        start_id=start_id,
        end_id=end_id
    )

    drift_summary = None
    drift_metrics = []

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

            drift_metrics.append(
                ("feature_drift_score", float(value), feature)
            )

    if drift_summary is None:
        raise ValueError("Drift summary missing from report")

    share = float(drift_summary["share"])
    count = int(drift_summary["count"])
    detected = int(share >= DRIFT_THRESHOLD)

    drift_metrics.extend([
        ("drift_share", share, None),
        ("drifted_features", count, None),
        ("drift_detected", detected, None)
    ])

    store_monitoring_metrics(
        report_type="drift",
        sample_size=window_count,
        metrics=drift_metrics,
        start_id=start_id,
        end_id=end_id
    )

    DRIFT_SHARE.set(share)
    DRIFTED_FEATURES.set(count)
    DRIFT_DETECTED.set(detected)

    LABELED_PREDICTIONS.set(labeled_count)
    LABEL_COVERAGE.set(coverage)

    PERFORMANCE_AVAILABLE.set(0)

    for name in METRIC_NAMES.values():
        PERFORMANCE_METRICS.labels(
            metric=name
        ).set(float("nan"))

    performance = generate_performance_report(
        name="automated",
        start_id=start_id,
        end_id=end_id
    )

    performance_metrics = []

    if performance is not None:
        for metric in performance["results"]["metrics"]:
            raw_name = metric.get(
                "metric_name",
                metric.get("metric_id", "")
            )

            base_name = raw_name.split("(", 1)[0]
            name = METRIC_NAMES.get(base_name)
            value = metric.get("value")

            if name is not None and isinstance(value, (int, float)):
                if math.isfinite(value):
                    performance_metrics.append(
                        (name, float(value), None)
                    )

        if performance_metrics:
            store_monitoring_metrics(
                report_type="performance",
                sample_size=performance["sample_size"],
                metrics=performance_metrics,
                model_version=performance["model_version"],
                start_id=start_id,
                end_id=end_id
            )

            for name, value, _ in performance_metrics:
                PERFORMANCE_METRICS.labels(
                    metric=name
                ).set(value)

            PERFORMANCE_AVAILABLE.set(1)

    store_monitoring_metrics(
        report_type="performance",
        sample_size=window_count,
        metrics=[
            ("label_coverage", coverage, None),
            ("labeled_predictions", labeled_count, None),
            (
                "performance_available",
                int(bool(performance_metrics)),
                None
            )
        ],
        start_id=start_id,
        end_id=end_id
    )

    LAST_SUCCESS.set(time.time())
    MONITOR_SUCCESS.set(1)

    logger.info(
        "Monitoring complete: window=%s-%s, "
        "drifted_features=%s, drift_share=%.2f%%, "
        "labeled=%s/%s, performance_metrics=%s",
        start_id,
        end_id,
        count,
        share * 100,
        labeled_count,
        window_count,
        len(performance_metrics)
    )


if __name__ == "__main__":
    start_http_server(9101)

    logger.info("Monitoring metrics available on port 9101")

    while True:
        try:
            run_monitoring_cycle()

        except Exception:
            MONITOR_ERRORS.inc()
            MONITOR_SUCCESS.set(0)
            logger.exception("Monitoring cycle failed")

        time.sleep(INTERVAL)
