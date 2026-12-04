#!/usr/bin/env bash

set -euo pipefail

cd "$(dirname "$0")/.."

echo "Initializing Credit Risk MLOps Platform"

docker compose up -d --build --wait

echo "Checking API health"
curl --fail http://127.0.0.1:8000/health
echo

echo "Initialization complete"
echo "Frontend:   http://127.0.0.1:8501"
echo "FastAPI:    http://127.0.0.1:8000/docs"
echo "MLflow:     http://127.0.0.1:5001"
echo "Prefect:    http://127.0.0.1:4200"
echo "Prometheus: http://127.0.0.1:9090"
echo "Grafana:    http://127.0.0.1:3000"
echo "Monitoring: http://127.0.0.1:9101/metrics"
