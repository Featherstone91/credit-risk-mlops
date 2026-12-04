import logging
import os
import time
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response
from mlflow import MlflowClient
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, ConfigDict, Field

from src.database import log_prediction
from src.metrics import (
    DEFAULT_PROBABILITY,
    HTTP_DURATION,
    HTTP_REQUESTS,
    INFERENCE_DURATION,
    PREDICTIONS,
)

logger = logging.getLogger(__name__)

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5001"
)

MODEL_NAME = "credit-risk-model"
MODEL_ALIAS = "champion"

model = None
model_version = None


class CreditRiskInput(BaseModel):

    model_config = ConfigDict(
        strict=True,
        extra="forbid"
    )

    LIMIT_BAL: int = Field(gt=0)

    PAY_0: int = Field(ge=-2, le=9)
    PAY_2: int = Field(ge=-2, le=9)
    PAY_3: int = Field(ge=-2, le=9)
    PAY_4: int = Field(ge=-2, le=9)
    PAY_5: int = Field(ge=-2, le=9)
    PAY_6: int = Field(ge=-2, le=9)

    BILL_AMT1: int
    BILL_AMT2: int
    BILL_AMT3: int
    BILL_AMT4: int
    BILL_AMT5: int
    BILL_AMT6: int

    PAY_AMT1: int = Field(ge=0)
    PAY_AMT2: int = Field(ge=0)
    PAY_AMT3: int = Field(ge=0)
    PAY_AMT4: int = Field(ge=0)
    PAY_AMT5: int = Field(ge=0)
    PAY_AMT6: int = Field(ge=0)


@asynccontextmanager
async def lifespan(app: FastAPI):

    global model, model_version

    mlflow.set_tracking_uri(TRACKING_URI)

    client = MlflowClient()

    registered_version = (
        client.get_model_version_by_alias(
            MODEL_NAME,
            MODEL_ALIAS
        )
    )

    model_version = registered_version.version

    model_uri = f"models:/{MODEL_NAME}/{model_version}"

    model = mlflow.sklearn.load_model(model_uri)

    print(f"Loaded model: {MODEL_NAME}")
    print(f"Model version: {model_version}")

    yield

    model = None


app = FastAPI(
    title="Credit Risk Prediction API",
    description="Machine learning API for credit default prediction",
    version="1.0.0",
    lifespan=lifespan
)



@app.middleware("http")
async def collect_http_metrics(request: Request, call_next):
    if request.url.path == "/metrics":
        return await call_next(request)

    start = time.perf_counter()
    status = 500

    try:
        response = await call_next(request)
        status = response.status_code
        return response

    finally:
        route = request.scope.get("route")
        endpoint = getattr(route, "path", "unmatched")

        HTTP_REQUESTS.labels(
            method=request.method,
            endpoint=endpoint,
            status=str(status)
        ).inc()

        HTTP_DURATION.labels(
            method=request.method,
            endpoint=endpoint
        ).observe(time.perf_counter() - start)


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(
        content=generate_latest(),
        media_type=CONTENT_TYPE_LATEST
    )


@app.get("/")
def home():

    return {
        "application": "Credit Risk Prediction API",
        "version": "1.0.0",
        "documentation": "/docs"
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": model is not None,
        "model_name": MODEL_NAME,
        "model_version": model_version
    }


@app.post("/predict")
def predict(customer: CreditRiskInput):

    start_time = time.perf_counter()

    features = customer.model_dump()

    input_data = pd.DataFrame(
        [features]
    ).astype("int64")

    input_data = input_data[
        list(model.feature_names_in_)
    ]

    prediction = int(
        model.predict(input_data)[0]
    )

    probability = float(
        model.predict_proba(input_data)[0][1]
    )

    latency_ms = (
        time.perf_counter() - start_time
    ) * 1000

    try:
        prediction_id = log_prediction(
            model_name=MODEL_NAME,
            model_version=model_version,
            input_features=features,
            prediction=prediction,
            default_probability=probability,
            latency_ms=latency_ms
        )
    except Exception:
        logger.exception("Prediction logging failed")
        raise HTTPException(
            status_code=503,
            detail="Prediction database unavailable"
        )

    PREDICTIONS.labels(
        predicted_class=str(prediction),
        model_version=str(model_version)
    ).inc()

    INFERENCE_DURATION.observe(latency_ms / 1000)

    DEFAULT_PROBABILITY.observe(probability)

    return {
        "prediction_id": prediction_id,
        "prediction": prediction,
        "default_probability": round(probability, 6),
        "predicted_class": (
            "Default" if prediction == 1
            else "No Default"
        ),
        "model_name": MODEL_NAME,
        "model_version": model_version,
        "latency_ms": round(latency_ms, 3)
    }
