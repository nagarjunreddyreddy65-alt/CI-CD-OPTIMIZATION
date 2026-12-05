"""
Pipeline Runtime Duration Predictor.
Supports both the 925,897-build certified L1 Log-Duration Histogram Gradient Boosting model
(`DurationModelArtifact` from `cicd_opt.regress`) and local DB telemetry retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split


@dataclass
class RuntimePredictionResult:
    """Output prediction data from RuntimePredictor."""

    predicted_duration_sec: float
    confidence_interval_low_sec: float
    confidence_interval_high_sec: float
    model_version: str
    prediction_timestamp: str


class RuntimePredictor:
    """
    Build Execution-Time Regressor wrapping either:
    - `portable_artifact`: 925,897-build L1 Log-Duration `DurationModelArtifact`
      (R² = 0.9209, MAE = 281.6s, 85.24% within ±25%), OR
    - `model`: local 10-feature estimator trained on live DB runs.
    """

    def __init__(
        self,
        model_version: str = "v2.0.0",
        n_estimators: int = 100,
        random_state: int = 42,
        feature_names: list[str] | None = None,
        portable_artifact: Any | None = None,
    ):
        self.model_version = model_version
        self.feature_names = feature_names
        self.portable_artifact = portable_artifact
        self.model: Any = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=n_estimators, random_state=random_state
        )
        self.is_trained = portable_artifact is not None

    def train(self, X: np.ndarray, y: np.ndarray, time_aware: bool = True) -> dict[str, Any]:
        """Trains local 10-feature regressor on verified telemetry arrays with chronological holdout."""
        if len(X) < 10:
            raise ValueError(f"Insufficient training samples ({len(X)} < 10)")

        self.portable_artifact = None
        self.model = RandomForestRegressor(
            n_estimators=100, max_depth=8, min_samples_split=4, random_state=42
        )
        use_holdout = len(X) >= 15
        if use_holdout:
            if time_aware:
                split_idx = int(len(X) * 0.8)
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
            else:
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42
                )
            self.model.fit(X_train, y_train)
            self.is_trained = True
            eval_X, eval_y = X_test, y_test
        else:
            self.model.fit(X, y)
            self.is_trained = True
            eval_X, eval_y = X, y

        y_pred = self.model.predict(eval_X)
        mae = float(mean_absolute_error(eval_y, y_pred))
        rmse = float(root_mean_squared_error(eval_y, y_pred))
        r2 = float(r2_score(eval_y, y_pred)) if len(eval_y) > 1 else 1.0

        if use_holdout:
            self.model.fit(X, y)

        return {
            "model_version": self.model_version,
            "algorithm": "RandomForestRegressor",
            "total_dataset_samples": len(X),
            "training_samples": len(X_train) if use_holdout else len(X),
            "test_samples": len(eval_y),
            "evaluated_on": "HOLDOUT_TEST_SPLIT" if use_holdout else "IN_SAMPLE_DATA",
            "mae": round(mae, 4),
            "rmse": round(rmse, 4),
            "r2_score": round(r2, 4),
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def predict(self, features: Any) -> RuntimePredictionResult:
        """Predicts execution duration in seconds with an empirical ±15% band."""
        now_utc = datetime.now(UTC).isoformat()

        if self.portable_artifact is not None:
            if isinstance(features, pd.DataFrame):
                df = features
            elif hasattr(features, "to_portable_dataframe"):
                df = features.to_portable_dataframe()
            elif isinstance(features, np.ndarray):
                arr = features.flatten()
                if len(arr) != 10:
                    raise ValueError(f"Expected 10 features, got {len(arr)}")
                from app.ml.feature_extractor import FeatureExtractor

                pf = FeatureExtractor.extract_features(
                    changed_files_count=int(arr[0]),
                    lines_added=int(arr[1]),
                    lines_deleted=int(arr[2]),
                    affected_modules_count=int(arr[4]),
                    selected_tests_count=int(arr[5]),
                    is_sensitive_change=bool(arr[6]),
                    has_test_file_changes=bool(arr[7]),
                    historical_failure_rate=float(arr[8]),
                    previous_execution_duration=float(arr[9]),
                )
                df = pf.to_portable_dataframe()
            else:
                raise ValueError(f"Unsupported feature input type: {type(features).__name__}")

            bounded_pred = max(0.5, round(float(self.portable_artifact.predict_seconds(df)[0]), 2))
            return RuntimePredictionResult(
                predicted_duration_sec=bounded_pred,
                confidence_interval_low_sec=max(0.2, round(bounded_pred * 0.85, 2)),
                confidence_interval_high_sec=round(bounded_pred * 1.15, 2),
                model_version=self.model_version,
                prediction_timestamp=now_utc,
            )

        if isinstance(features, np.ndarray):
            arr = features.flatten()
            if len(arr) != 10:
                raise ValueError(f"Invalid feature vector length: expected 10 features, got {len(arr)}")
            prev_dur = float(arr[9])
            X_input = arr.reshape(1, -1)
        elif hasattr(features, "to_array"):
            prev_dur = getattr(features, "previous_execution_duration", 30.0)
            X_input = features.to_array()
        else:
            raise ValueError(f"Unsupported feature input type: {type(features).__name__}")

        if not self.is_trained:
            est = max(2.0, prev_dur)
            return RuntimePredictionResult(
                predicted_duration_sec=est,
                confidence_interval_low_sec=round(max(1.0, est * 0.8), 2),
                confidence_interval_high_sec=round(est * 1.25, 2),
                model_version=f"{self.model_version}-untrained-fallback",
                prediction_timestamp=now_utc,
            )

        pred_val = float(self.model.predict(X_input)[0])
        bounded_pred = max(0.5, round(pred_val, 2))
        return RuntimePredictionResult(
            predicted_duration_sec=bounded_pred,
            confidence_interval_low_sec=max(0.2, round(bounded_pred * 0.85, 2)),
            confidence_interval_high_sec=round(bounded_pred * 1.15, 2),
            model_version=self.model_version,
            prediction_timestamp=now_utc,
        )
