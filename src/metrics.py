from prometheus_client import Counter, Histogram


HTTP_REQUESTS = Counter(
    "credit_risk_http_requests_total",
    "Total HTTP requests",
    ["method", "endpoint", "status"]
)

HTTP_DURATION = Histogram(
    "credit_risk_http_request_duration_seconds",
    "HTTP request duration in seconds",
    ["method", "endpoint"],
    buckets=(
        0.005, 0.01, 0.025, 0.05,
        0.075, 0.1, 0.25, 0.5,
        1, 2.5, 5, 10
    )
)

PREDICTIONS = Counter(
    "credit_risk_predictions_total",
    "Successful credit risk predictions",
    ["predicted_class", "model_version"]
)

INFERENCE_DURATION = Histogram(
    "credit_risk_inference_duration_seconds",
    "Model inference duration in seconds",
    buckets=(
        0.005, 0.01, 0.025, 0.05,
        0.075, 0.1, 0.25, 0.5, 1, 2.5
    )
)

DEFAULT_PROBABILITY = Histogram(
    "credit_risk_default_probability",
    "Distribution of predicted default probabilities",
    buckets=(
        0.1, 0.2, 0.3, 0.4, 0.5,
        0.6, 0.7, 0.8, 0.9, 1.0
    )
)
