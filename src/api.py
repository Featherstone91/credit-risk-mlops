import os
import time
import logging
from contextlib import asynccontextmanager

import mlflow
import mlflow.sklearn
import pandas as pd

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from mlflow import MlflowClient
from src.database import log_prediction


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
        logging.exception("Prediction logging failed")
        raise HTTPException(
            status_code=503,
            detail="Prediction database unavailable"
        )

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
