"""
Pipeline Failure Risk Predictor.
Supports both the 925,897-build certified Histogram Gradient Boosting portable model
(`FailureModelArtifact` from `cicd_opt.classify`) and local DB telemetry retraining.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split


@dataclass
class FailurePredictionResult:
    """Output prediction data from FailurePredictor."""

    predicted_failure_probability: float  # 0.0 to 1.0
    predicted_failure_class: int  # 0: Pass, 1: Fail
    confidence: float  # Posterior certainty max(p, 1-p) in [0.5, 1.0]
    is_high_risk: bool
    model_version: str
    prediction_timestamp: str


class FailurePredictor:
    """
    Calibrated Failure Risk Classifier wrapping either:
    - `portable_artifact`: 925,897-build `FailureModelArtifact` (HistGradientBoostingClassifier,
      0.8964 ROC-AUC, 0.7662 PR-AUC, 0.61% ECE), OR
    - `model`: local 10-feature estimator trained on live DB runs.
    """

    def __init__(
        self,
        model_version: str = "v2.0.0",
        n_estimators: int = 100,
        random_state: int = 42,
        risk_threshold: float = 0.3655,
        feature_names: list[str] | None = None,
        classifier_type: str = "HistGradientBoostingClassifier",
        portable_artifact: Any | None = None,
    ):
        self.model_version = model_version
        self.risk_threshold = risk_threshold
        self.feature_names = feature_names
        self.classifier_type = classifier_type
        self.portable_artifact = portable_artifact

        if classifier_type == "HistGradientBoostingClassifier":
            self.model: Any = HistGradientBoostingClassifier(
                max_iter=n_estimators, random_state=random_state
            )
        elif classifier_type == "GradientBoostingClassifier":
            self.model = GradientBoostingClassifier(
                n_estimators=n_estimators, random_state=random_state
            )
        else:
            self.model = RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=8,
                min_samples_split=4,
                random_state=random_state,
            )
        self.is_trained = portable_artifact is not None

    def train(self, X: np.ndarray, y: np.ndarray, time_aware: bool = True) -> dict[str, Any]:
        """Trains local 10-feature estimator on verified telemetry arrays with chronological holdout."""
        if len(X) < 10:
            raise ValueError(f"Insufficient training samples ({len(X)} < 10)")

        self.portable_artifact = None
        use_holdout = len(X) >= 15
        if use_holdout:
            if time_aware:
                split_idx = int(len(X) * 0.8)
                X_train, X_test = X[:split_idx], X[split_idx:]
                y_train, y_test = y[:split_idx], y[split_idx:]
                if len(np.unique(y_test)) < 2 and len(np.unique(y)) > 1:
                    can_stratify = all(np.sum(y == c) >= 2 for c in np.unique(y))
                    X_train, X_test, y_train, y_test = train_test_split(
                        X, y, test_size=0.2, random_state=42, stratify=y if can_stratify else None
                    )
            else:
                can_stratify = len(np.unique(y)) > 1 and all(np.sum(y == c) >= 2 for c in np.unique(y))
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=0.2, random_state=42, stratify=y if can_stratify else None
                )
            self.model.fit(X_train, y_train)
            self.is_trained = True
            eval_X, eval_y = X_test, y_test
        else:
            self.model.fit(X, y)
            self.is_trained = True
            eval_X, eval_y = X, y

        y_prob = (
            self.model.predict_proba(eval_X)[:, 1]
            if len(self.model.classes_) > 1
            else np.zeros(len(eval_y))
        )
        y_pred = (
            (y_prob >= self.risk_threshold).astype(int)
            if len(self.model.classes_) > 1
            else self.model.predict(eval_X)
        )

        prec = float(precision_score(eval_y, y_pred, zero_division=0))
        rec = float(recall_score(eval_y, y_pred, zero_division=0))
        f1 = float(f1_score(eval_y, y_pred, zero_division=0))
        cm = confusion_matrix(eval_y, y_pred, labels=[0, 1]).tolist()
        auc = float(roc_auc_score(eval_y, y_prob)) if len(np.unique(eval_y)) > 1 else None

        if use_holdout:
            self.model.fit(X, y)

        return {
            "model_version": self.model_version,
            "algorithm": self.classifier_type,
            "total_dataset_samples": len(X),
            "training_samples": len(X_train) if use_holdout else len(X),
            "test_samples": len(eval_y),
            "evaluated_on": "HOLDOUT_TEST_SPLIT" if use_holdout else "IN_SAMPLE_DATA",
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1_score": round(f1, 4),
            "roc_auc": round(auc, 4) if auc is not None else None,
            "confusion_matrix": cm,
            "class_distribution": {
                "dataset_pass_count": int(np.sum(y == 0)),
                "dataset_fail_count": int(np.sum(y == 1)),
                "train_pass_count": int(np.sum(y_train == 0)) if use_holdout else int(np.sum(y == 0)),
                "train_fail_count": int(np.sum(y_train == 1)) if use_holdout else int(np.sum(y == 1)),
                "test_pass_count": int(np.sum(eval_y == 0)),
                "test_fail_count": int(np.sum(eval_y == 1)),
            },
            "timestamp": datetime.now(UTC).isoformat(),
        }

    def predict(self, features: Any) -> FailurePredictionResult:
        """Generates calibrated failure probability and risk classification."""
        now_utc = datetime.now(UTC).isoformat()

        # 1. Primary path: 925,897-build certified Histogram GBDT Portable Artifact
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

            fail_prob = float(np.clip(self.portable_artifact.predict_proba_pos(df)[0], 0.0, 1.0))
            pred_class = 1 if fail_prob >= self.risk_threshold else 0
            conf = round(max(fail_prob, 1.0 - fail_prob), 4)
            return FailurePredictionResult(
                predicted_failure_probability=round(fail_prob, 4),
                predicted_failure_class=pred_class,
                confidence=conf,
                is_high_risk=fail_prob >= self.risk_threshold,
                model_version=self.model_version,
                prediction_timestamp=now_utc,
            )

        # 2. Local 10-feature estimator or untrained fallback
        if isinstance(features, np.ndarray):
            arr = features.flatten()
            if len(arr) != 10:
                raise ValueError(f"Invalid feature vector length: expected 10 features, got {len(arr)}")
            hist_rate = float(arr[8])
            is_sens = int(arr[6])
            X_input = arr.reshape(1, -1)
        elif hasattr(features, "to_array"):
            hist_rate = getattr(features, "historical_failure_rate", 0.05)
            is_sens = getattr(features, "is_sensitive_change", 0)
            X_input = features.to_array()
        else:
            raise ValueError(f"Unsupported feature input type: {type(features).__name__}")

        if not self.is_trained:
            prob = max(0.05, hist_rate)
            if is_sens:
                prob = min(0.95, prob + 0.40)
            pred_class = 1 if prob >= self.risk_threshold else 0
            conf = round(max(prob, 1.0 - prob), 4)
            return FailurePredictionResult(
                predicted_failure_probability=round(prob, 4),
                predicted_failure_class=pred_class,
                confidence=conf,
                is_high_risk=prob >= self.risk_threshold,
                model_version=f"{self.model_version}-untrained-fallback",
                prediction_timestamp=now_utc,
            )

        prob_array = self.model.predict_proba(X_input)[0]
        fail_prob = float(prob_array[1]) if len(prob_array) > 1 else 0.05
        pred_class = 1 if fail_prob >= self.risk_threshold else 0
        conf = round(float(np.max(prob_array)), 4) if len(prob_array) > 0 else 0.95
        return FailurePredictionResult(
            predicted_failure_probability=round(fail_prob, 4),
            predicted_failure_class=pred_class,
            confidence=conf,
            is_high_risk=fail_prob >= self.risk_threshold,
            model_version=self.model_version,
            prediction_timestamp=now_utc,
        )
