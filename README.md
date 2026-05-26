# ModelWatch AI — Production ML Observability Platform

## What it does

ModelWatch AI is a full-stack system that exposes a machine learning model through an API and monitors it like a production service.

It lets you:

- Serve predictions through a FastAPI inference API
- Track model behavior in real time (latency, errors, confidence, drift)
- Visualize system health using Grafana dashboards
- Monitor metrics via Prometheus
- Track every training run using MLflow

In simple terms: it turns an ML model into a production service with full observability.

---

## How it works

When the system runs, all components work together inside a Docker network:

1. A FastAPI service hosts the ML model
   - /predict returns predictions
   - /metrics exposes runtime metrics
   - /health checks service status

2. Every request generates metrics
   - request count
   - latency
   - prediction confidence
   - error rate
   - simulated drift signals

3. Prometheus scrapes these metrics every few seconds
   - stores them as time-series data
   - calculates trends (P50, P95, P99 latency, etc.)

4. Grafana reads Prometheus data
   - displays dashboards for traffic, latency, drift, and anomalies
   - shows real-time model health

5. MLflow runs during startup
   - trains a fresh model
   - logs parameters, metrics, and artifacts
   - tracks experiment history for comparison

Overall flow:

Request → FastAPI → Metrics generated → Prometheus collects → Grafana visualizes
Training → MLflow logs → model version stored

---

## Tech Stack

| Layer | Technology |
|------|------------|
| API / Inference | FastAPI + Uvicorn |
| ML Model | scikit-learn (GradientBoostingClassifier) |
| Metrics Collection | Prometheus |
| Visualization | Grafana |
| Experiment Tracking | MLflow |
| Containerization | Docker + Docker Compose |