#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

echo "Initializing Credit Risk MLOps Platform"

if [ ! -f .env ]; then
    cp .env.example .env
    echo "Environment configuration created"
fi

mkdir -p data/raw mlartifacts reports

if [ ! -f "data/raw/default of credit card clients.xls" ]; then
    echo "Downloading training dataset"

    curl --fail --location --retry 3 \
        "https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip" \
        -o data/raw/dataset.zip

    unzip -o data/raw/dataset.zip -d data/raw
    rm data/raw/dataset.zip
fi

test -s "data/raw/default of credit card clients.xls"

if [ ! -e mlflow.db ]; then
    touch mlflow.db
fi

docker volume inspect credit-risk-pgdata >/dev/null 2>&1 || \
    docker volume create credit-risk-pgdata

echo "Building application image"
docker compose build mlflow monitor

echo "Starting infrastructure"
docker compose up -d --wait postgres mlflow prefect

echo "Checking model registry"

docker compose run --rm -T --no-deps trainer python - <<'PY'
import os
import mlflow

from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from src.pipeline import credit_risk_pipeline

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
client = MlflowClient()

try:
    champion = client.get_model_version_by_alias(
        "credit-risk-model", "champion"
    )
    print(f"Existing champion preserved: version {champion.version}")

except MlflowException as exc:
    if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
        raise

    print("No champion found. Running initial training.")
    credit_risk_pipeline(register_model=True)
PY

echo "Starting prediction services"
docker compose up -d --wait api frontend

echo "Starting monitoring infrastructure"
docker compose up -d --wait monitor-service prometheus grafana

echo "Checking API health"
curl --fail http://127.0.0.1:8000/health

echo
echo "Initialization complete"
echo "Frontend: http://127.0.0.1:8501"
echo "FastAPI:  http://127.0.0.1:8000/docs"
echo "MLflow:   http://127.0.0.1:5001"
echo "Prefect:  http://127.0.0.1:4200"

echo "Prometheus: http://127.0.0.1:9090"
echo "Grafana:    http://127.0.0.1:3000"
echo "Monitoring: http://127.0.0.1:9101/metrics"
