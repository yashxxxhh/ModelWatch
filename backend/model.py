import os
import uuid
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from logger import get_logger

logger = get_logger(__name__)

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000")


class ModelRegistry:
    """Trains, evaluates, and registers a GBT model with MLflow."""

    def __init__(self):
        self.model: GradientBoostingClassifier | None = None
        self.scaler: StandardScaler | None = None
        self.version = f"v1.{uuid.uuid4().hex[:6]}"
        self.run_id: str = ""
        self.params: dict = {}
        self.logged_metrics: dict = {}

    def train_and_register(self):
        mlflow.set_tracking_uri(MLFLOW_URI)
        mlflow.set_experiment("modelwatch-inference")

        # Synthetic classification dataset — 10 features, 3 classes
        X, y = make_classification(
            n_samples=5000,
            n_features=10,
            n_informative=7,
            n_classes=3,
            n_clusters_per_class=1,
            random_state=42,
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        self.params = {
            "n_estimators": 120,
            "learning_rate": 0.08,
            "max_depth": 4,
            "subsample": 0.85,
            "random_state": 42,
        }

        model = GradientBoostingClassifier(**self.params)
        model.fit(X_train_s, y_train)

        y_pred = model.predict(X_test_s)
        y_proba = model.predict_proba(X_test_s)

        metrics = {
            "accuracy": round(accuracy_score(y_test, y_pred), 4),
            "f1_weighted": round(f1_score(y_test, y_pred, average="weighted"), 4),
            "roc_auc_ovr": round(roc_auc_score(y_test, y_proba, multi_class="ovr"), 4),
        }

        with mlflow.start_run(run_name=f"train-{self.version}") as run:
            mlflow.log_params(self.params)
            mlflow.log_metrics(metrics)
            mlflow.set_tag("model_version", self.version)
            mlflow.set_tag("framework", "sklearn-GBT")
            mlflow.sklearn.log_model(model, artifact_path="model")
            self.run_id = run.info.run_id

        self.model = model
        self.scaler = scaler
        self.logged_metrics = metrics

        logger.info(
            "Model trained and registered",
            extra={"version": self.version, "metrics": metrics, "run_id": self.run_id}
        )
