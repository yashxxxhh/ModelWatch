import time
import random
import logging
import json
from contextlib import asynccontextmanager

import numpy as np
import mlflow
import mlflow.sklearn
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field
from prometheus_client import (
    Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
)
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

from logger import get_logger
from model import ModelRegistry

logger = get_logger(__name__)

# ── Prometheus metrics ────────────────────────────────────────────────────────
REQUEST_COUNT = Counter(
    "modelwatch_requests_total",
    "Total inference requests",
    ["endpoint", "status"]
)
REQUEST_LATENCY = Histogram(
    "modelwatch_request_latency_seconds",
    "Inference latency in seconds",
    ["endpoint"],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
)
PREDICTION_CONFIDENCE = Histogram(
    "modelwatch_prediction_confidence",
    "Model prediction confidence score",
    buckets=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)
ERROR_RATE = Counter(
    "modelwatch_errors_total",
    "Total prediction errors",
    ["error_type"]
)
ACTIVE_REQUESTS = Gauge(
    "modelwatch_active_requests",
    "Currently active inference requests"
)
MODEL_DRIFT_SCORE = Gauge(
    "modelwatch_drift_score",
    "Simulated feature drift score (0–1)"
)
ANOMALY_ALERTS = Counter(
    "modelwatch_anomaly_alerts_total",
    "Latency anomaly alerts triggered"
)

# ── Lifespan ──────────────────────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Booting ModelWatch AI — training model & registering with MLflow")
    app.state.registry = ModelRegistry()
    app.state.registry.train_and_register()
    logger.info("Model ready", extra={"model_version": app.state.registry.version})
    yield
    logger.info("Shutting down ModelWatch AI")

app = FastAPI(title="ModelWatch AI", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

# ── Schemas ───────────────────────────────────────────────────────────────────
class PredictRequest(BaseModel):
    features: list[float] = Field(..., min_length=10, max_length=10, example=[0.5]*10)

class PredictResponse(BaseModel):
    prediction: int
    confidence: float
    model_version: str
    latency_ms: float
    anomaly_flag: bool

class HealthResponse(BaseModel):
    status: str
    model_version: str
    mlflow_run_id: str

# ── Middleware: latency tracking ──────────────────────────────────────────────
@app.middleware("http")
async def metrics_middleware(request: Request, call_next):
    ACTIVE_REQUESTS.inc()
    start = time.perf_counter()
    try:
        response = await call_next(request)
        return response
    finally:
        elapsed = time.perf_counter() - start
        ACTIVE_REQUESTS.dec()
        path = request.url.path
        if path not in ("/metrics", "/health"):
            REQUEST_LATENCY.labels(endpoint=path).observe(elapsed)
            if elapsed > 0.2:
                ANOMALY_ALERTS.inc()
                logger.warning(
                    "Latency anomaly detected",
                    extra={"path": path, "latency_ms": round(elapsed * 1000, 2)}
                )

# ── Routes ────────────────────────────────────────────────────────────────────
@app.get("/health", response_model=HealthResponse)
def health(request: Request):
    reg = request.app.state.registry
    return HealthResponse(
        status="ok",
        model_version=reg.version,
        mlflow_run_id=reg.run_id
    )

@app.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    reg = request.app.state.registry
    start = time.perf_counter()

    try:
        X = np.array(body.features).reshape(1, -1)
        X_scaled = reg.scaler.transform(X)

        # Simulate occasional slow predictions (realistic)
        if random.random() < 0.05:
            time.sleep(random.uniform(0.2, 0.4))

        proba = reg.model.predict_proba(X_scaled)[0]
        prediction = int(np.argmax(proba))
        confidence = float(np.max(proba))

        # Simulate drift score
        drift = float(np.std(body.features) * random.uniform(0.8, 1.2))
        MODEL_DRIFT_SCORE.set(min(drift, 1.0))

        latency_ms = (time.perf_counter() - start) * 1000
        anomaly = latency_ms > 200

        PREDICTION_CONFIDENCE.observe(confidence)
        REQUEST_COUNT.labels(endpoint="/predict", status="success").inc()

        logger.info(
            "Prediction complete",
            extra={
                "prediction": prediction,
                "confidence": round(confidence, 4),
                "latency_ms": round(latency_ms, 2),
                "anomaly": anomaly,
            }
        )

        return PredictResponse(
            prediction=prediction,
            confidence=confidence,
            model_version=reg.version,
            latency_ms=round(latency_ms, 2),
            anomaly_flag=anomaly
        )

    except Exception as e:
        ERROR_RATE.labels(error_type=type(e).__name__).inc()
        REQUEST_COUNT.labels(endpoint="/predict", status="error").inc()
        logger.error("Prediction failed", extra={"error": str(e)})
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/model/info")
def model_info(request: Request):
    reg = request.app.state.registry
    return {
        "version": reg.version,
        "run_id": reg.run_id,
        "params": reg.params,
        "metrics": reg.logged_metrics,
    }
