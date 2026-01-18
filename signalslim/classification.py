"""
Classification pipeline for evaluating downsampling impact on ML performance.

Implements an automated time series classification pipeline:
1. Feature extraction using tsfresh
2. Feature selection using Boruta
3. Classification using Random Forest with cross-validation
"""

import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from joblib import Parallel, delayed
from tqdm import tqdm


def _get_n_jobs(n_jobs: int) -> int:
    """Convert n_jobs to actual number, handling -1 case."""
    if n_jobs == -1:
        try:
            cpu_count = os.cpu_count()
            return max(1, cpu_count if cpu_count else 1)
        except Exception:
            return 1
    return max(1, n_jobs)


@dataclass
class ClassificationResult:
    """Results from classification pipeline."""

    accuracy: float
    accuracy_std: float
    f1_score: float
    precision: float
    recall: float
    roc_auc: float
    feature_extraction_time: float
    total_time: float
    n_features_selected: int
    per_class_sensitivity: dict[Any, float] = field(default_factory=dict)
    per_class_specificity: dict[Any, float] = field(default_factory=dict)
    fold_accuracies: list[float] = field(default_factory=list)
    feature_importances: dict[str, float] = field(default_factory=dict)


class ClassificationPipeline:
    """
    Automated time series classification pipeline.

    Combines tsfresh feature extraction, Boruta feature selection,
    and Random Forest classification with stratified cross-validation.
    """

    def __init__(
        self,
        n_folds: int = 10,
        n_estimators: int = 200,
        boruta_max_iter: int = 100,
        random_state: int = 42,
        n_jobs: int = -1,
        use_efficient_features: bool = True,
    ):
        """
        Initialize classification pipeline.

        Args:
            n_folds: Number of cross-validation folds
            n_estimators: Number of trees in Random Forest
            boruta_max_iter: Maximum iterations for Boruta
            random_state: Random seed for reproducibility
            n_jobs: Number of parallel jobs (-1 for all CPUs)
            use_efficient_features: If True, use EfficientFC features (recommended)
        """
        self.n_folds = n_folds
        self.n_estimators = n_estimators
        self.boruta_max_iter = boruta_max_iter
        self.random_state = random_state
        self.n_jobs = n_jobs
        self.use_efficient_features = use_efficient_features

    def _extract_features(
        self,
        signals: list[NDArray[np.floating]],
        signal_ids: list[Any] | None = None,
    ) -> tuple[pd.DataFrame, float]:
        """
        Extract tsfresh features from signals.

        Args:
            signals: List of 1D signal arrays
            signal_ids: Optional list of signal identifiers

        Returns:
            Tuple of (feature DataFrame, extraction time in seconds)
        """
        from tsfresh import extract_features
        from tsfresh.feature_extraction import EfficientFCParameters, MinimalFCParameters

        if signal_ids is None:
            signal_ids = list(range(len(signals)))

        # Prepare data in tsfresh format
        data_rows = []
        for sig_id, sig in zip(signal_ids, signals):
            for t, val in enumerate(sig):
                data_rows.append({"id": sig_id, "time": t, "value": val})

        df = pd.DataFrame(data_rows)

        # Select feature set
        if self.use_efficient_features:
            fc_params = EfficientFCParameters()
        else:
            fc_params = MinimalFCParameters()

        start_time = time.perf_counter()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            features = extract_features(
                df,
                column_id="id",
                column_sort="time",
                column_value="value",
                default_fc_parameters=fc_params,
                n_jobs=_get_n_jobs(self.n_jobs),
                disable_progressbar=True,
            )

        extraction_time = time.perf_counter() - start_time

        # Clean up NaN and infinite values
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(0)

        return features, extraction_time

    def _boruta_select(
        self,
        X: pd.DataFrame,
        y: NDArray,
        fold_indices: list[tuple[NDArray, NDArray]],
    ) -> list[str]:
        """
        Perform Boruta feature selection with cross-validation.

        Args:
            X: Feature DataFrame
            y: Target labels
            fold_indices: List of (train_idx, val_idx) tuples

        Returns:
            List of selected feature names
        """
        try:
            from boruta import BorutaPy
        except ImportError:
            # Fallback to variance-based selection if Boruta not available
            return self._variance_select(X, top_k=100)

        feature_selections = []

        for train_idx, _ in fold_indices:
            X_train = X.iloc[train_idx].values
            y_train = y[train_idx]

            rf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )

            boruta = BorutaPy(
                rf,
                n_estimators="auto",
                max_iter=self.boruta_max_iter,
                random_state=self.random_state,
                verbose=0,
            )

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                boruta.fit(X_train, y_train)

            selected = X.columns[boruta.support_].tolist()
            feature_selections.append(set(selected))

        # Select features that appear in majority of folds
        all_features = set().union(*feature_selections)
        selected_features = [
            f for f in all_features if sum(f in s for s in feature_selections) >= self.n_folds // 2
        ]

        return selected_features if selected_features else list(X.columns[:50])

    def _variance_select(self, X: pd.DataFrame, top_k: int = 100) -> list[str]:
        """Fallback selection based on variance."""
        variances = X.var()
        return variances.nlargest(top_k).index.tolist()

    def _compute_per_class_metrics(
        self,
        y_true: NDArray,
        y_pred: NDArray,
        classes: list,
    ) -> tuple[dict, dict]:
        """Compute per-class sensitivity and specificity."""
        sensitivity = {}
        specificity = {}

        for cls in classes:
            # Binary masks for this class
            is_cls = y_true == cls
            pred_cls = y_pred == cls

            tp = np.sum(is_cls & pred_cls)
            fn = np.sum(is_cls & ~pred_cls)
            tn = np.sum(~is_cls & ~pred_cls)
            fp = np.sum(~is_cls & pred_cls)

            sensitivity[cls] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            specificity[cls] = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        return sensitivity, specificity

    def run(
        self,
        signals: list[NDArray[np.floating]],
        labels: NDArray,
        signal_ids: list[Any] | None = None,
    ) -> ClassificationResult:
        """
        Run the full classification pipeline.

        Args:
            signals: List of 1D signal arrays
            labels: Array of class labels
            signal_ids: Optional list of signal identifiers

        Returns:
            ClassificationResult with all metrics
        """
        total_start = time.perf_counter()

        # Extract features
        features, extraction_time = self._extract_features(signals, signal_ids)

        # Setup cross-validation
        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)
        fold_indices = list(skf.split(features, labels))

        # Feature selection
        selected_features = self._boruta_select(features, labels, fold_indices)
        X_selected = features[selected_features]

        # Classification with cross-validation
        fold_accuracies = []
        all_y_true = []
        all_y_pred = []
        all_y_proba = []
        feature_importances_list = []

        classes = np.unique(labels)

        for train_idx, val_idx in fold_indices:
            X_train = X_selected.iloc[train_idx].values
            X_val = X_selected.iloc[val_idx].values
            y_train = labels[train_idx]
            y_val = labels[val_idx]

            rf = RandomForestClassifier(
                n_estimators=self.n_estimators,
                random_state=self.random_state,
                n_jobs=self.n_jobs,
            )

            rf.fit(X_train, y_train)
            y_pred = rf.predict(X_val)
            y_proba = rf.predict_proba(X_val)

            fold_accuracies.append(accuracy_score(y_val, y_pred))
            all_y_true.extend(y_val)
            all_y_pred.extend(y_pred)
            all_y_proba.extend(y_proba)
            feature_importances_list.append(dict(zip(selected_features, rf.feature_importances_)))

        # Aggregate results
        all_y_true = np.array(all_y_true)
        all_y_pred = np.array(all_y_pred)
        all_y_proba = np.array(all_y_proba)

        # Compute metrics
        accuracy = np.mean(fold_accuracies)
        accuracy_std = np.std(fold_accuracies)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f1 = f1_score(all_y_true, all_y_pred, average="weighted")
            precision = precision_score(all_y_true, all_y_pred, average="weighted")
            recall = recall_score(all_y_true, all_y_pred, average="weighted")

            try:
                roc_auc = roc_auc_score(
                    all_y_true, all_y_proba, multi_class="ovr", average="weighted"
                )
            except ValueError:
                roc_auc = 0.0

        # Per-class metrics
        per_class_sensitivity, per_class_specificity = self._compute_per_class_metrics(
            all_y_true, all_y_pred, classes.tolist()
        )

        # Average feature importances
        avg_importances = {}
        for feat in selected_features:
            avg_importances[feat] = np.mean([fi.get(feat, 0) for fi in feature_importances_list])

        total_time = time.perf_counter() - total_start

        return ClassificationResult(
            accuracy=accuracy,
            accuracy_std=accuracy_std,
            f1_score=f1,
            precision=precision,
            recall=recall,
            roc_auc=roc_auc,
            feature_extraction_time=extraction_time,
            total_time=total_time,
            n_features_selected=len(selected_features),
            per_class_sensitivity=per_class_sensitivity,
            per_class_specificity=per_class_specificity,
            fold_accuracies=fold_accuracies,
            feature_importances=avg_importances,
        )


class FastClassificationPipeline:
    """
    Lightweight classification pipeline for rapid evaluation.

    Uses simpler features and no Boruta for faster iteration.
    Suitable for initial exploration of downsampling configurations.
    """

    def __init__(
        self,
        n_folds: int = 5,
        n_estimators: int = 100,
        random_state: int = 42,
    ):
        self.n_folds = n_folds
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _extract_simple_features(
        self,
        signals: list[NDArray[np.floating]],
    ) -> tuple[NDArray, float]:
        """Extract simple statistical features without tsfresh."""
        from scipy.signal import find_peaks

        start_time = time.perf_counter()

        features = []
        for sig in signals:
            feat = [
                np.mean(sig),
                np.std(sig),
                np.min(sig),
                np.max(sig),
                np.median(sig),
                np.percentile(sig, 25),
                np.percentile(sig, 75),
                len(find_peaks(sig)[0]) if len(sig) > 2 else 0,
                np.sum(np.abs(np.diff(np.sign(sig)))) / len(sig) if len(sig) > 1 else 0,
            ]
            features.append(feat)

        extraction_time = time.perf_counter() - start_time
        return np.array(features), extraction_time

    def run(
        self,
        signals: list[NDArray[np.floating]],
        labels: NDArray,
    ) -> ClassificationResult:
        """Run fast classification pipeline."""
        total_start = time.perf_counter()

        X, extraction_time = self._extract_simple_features(signals)

        skf = StratifiedKFold(n_splits=self.n_folds, shuffle=True, random_state=self.random_state)

        fold_accuracies = []
        for train_idx, val_idx in skf.split(X, labels):
            rf = RandomForestClassifier(
                n_estimators=self.n_estimators, random_state=self.random_state
            )
            rf.fit(X[train_idx], labels[train_idx])
            y_pred = rf.predict(X[val_idx])
            fold_accuracies.append(accuracy_score(labels[val_idx], y_pred))

        total_time = time.perf_counter() - total_start

        return ClassificationResult(
            accuracy=np.mean(fold_accuracies),
            accuracy_std=np.std(fold_accuracies),
            f1_score=0.0,  # Not computed in fast mode
            precision=0.0,
            recall=0.0,
            roc_auc=0.0,
            feature_extraction_time=extraction_time,
            total_time=total_time,
            n_features_selected=9,
            fold_accuracies=fold_accuracies,
        )
