"""
Ranking model for predicting optimal downsampling configurations.

Uses pairwise ranking with XGBoost to correlate distance metrics
with classification performance, then applies SHAP for interpretability.
"""

from dataclasses import dataclass, field
from itertools import combinations
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import kendalltau
import xgboost as xgb


@dataclass
class RankingResult:
    """Results from ranking model training and evaluation."""

    kendall_tau: float
    weighted_accuracies: dict[float, float]  # decay_rate -> accuracy
    shap_values: dict[str, float]
    predicted_ranking: list[str]  # Config names in predicted order
    actual_ranking: list[str]  # Config names in actual order
    feature_importances: dict[str, float] = field(default_factory=dict)


class RankingModel:
    """
    Pairwise ranking model using XGBoost.

    Learns to predict which of two downsampling configurations
    achieves better classification accuracy based on distance metrics.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 6,
        learning_rate: float = 0.1,
        random_state: int = 42,
    ):
        """
        Initialize ranking model.

        Args:
            n_estimators: Number of boosting rounds
            max_depth: Maximum tree depth
            learning_rate: Boosting learning rate
            random_state: Random seed
        """
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        self.model = None
        self._metric_names: list[str] = []

    def _create_pairwise_dataset(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
    ) -> tuple[NDArray, NDArray]:
        """
        Create pairwise comparison dataset.

        For each pair of configurations, creates a sample consisting of
        the difference in metrics and a label indicating which is better.

        Args:
            metrics_df: DataFrame with config names as index, metrics as columns
            accuracies: Dict mapping config names to classification accuracies

        Returns:
            Tuple of (X array of metric differences, y array of labels)
        """
        self._metric_names = list(metrics_df.columns)
        configs = list(metrics_df.index)

        X_list = []
        y_list = []

        for cfg1, cfg2 in combinations(configs, 2):
            # Metric differences
            diff = metrics_df.loc[cfg1].values - metrics_df.loc[cfg2].values

            # Label: 1 if cfg1 has higher accuracy, 0 otherwise
            acc1 = accuracies.get(cfg1, 0)
            acc2 = accuracies.get(cfg2, 0)
            label = 1 if acc1 > acc2 else 0

            X_list.append(diff)
            y_list.append(label)

            # Also add reverse comparison for balance
            X_list.append(-diff)
            y_list.append(1 - label)

        return np.array(X_list), np.array(y_list)

    def fit(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
    ) -> "RankingModel":
        """
        Train the ranking model.

        Args:
            metrics_df: DataFrame with config names as index, metrics as columns
            accuracies: Dict mapping config names to classification accuracies

        Returns:
            self for method chaining
        """
        X, y = self._create_pairwise_dataset(metrics_df, accuracies)

        self.model = xgb.XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            random_state=self.random_state,
            use_label_encoder=False,
            eval_metric="logloss",
        )

        self.model.fit(X, y)
        return self

    def predict_ranking(self, metrics_df: pd.DataFrame) -> list[str]:
        """
        Predict ranking of configurations based on metrics.

        Uses pairwise comparisons to determine overall ranking.

        Args:
            metrics_df: DataFrame with config names as index, metrics as columns

        Returns:
            List of config names ordered from best to worst
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        configs = list(metrics_df.index)
        wins = {cfg: 0 for cfg in configs}

        for cfg1, cfg2 in combinations(configs, 2):
            diff = metrics_df.loc[cfg1].values - metrics_df.loc[cfg2].values
            pred = self.model.predict(diff.reshape(1, -1))[0]

            if pred == 1:
                wins[cfg1] += 1
            else:
                wins[cfg2] += 1

        # Sort by wins (descending)
        ranked = sorted(configs, key=lambda x: wins[x], reverse=True)
        return ranked

    def compute_weighted_accuracy(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
        decay_rates: list[float] | None = None,
    ) -> dict[float, float]:
        """
        Compute weighted accuracy with exponential decay.

        Pairs with smaller accuracy differences receive higher weights,
        testing model performance on harder comparisons.

        Args:
            metrics_df: DataFrame with config names as index
            accuracies: Dict mapping config names to accuracies
            decay_rates: List of lambda values for exponential decay

        Returns:
            Dict mapping decay rates to weighted accuracies
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        if decay_rates is None:
            decay_rates = [5, 10, 20]

        configs = list(metrics_df.index)
        results = {}

        for decay in decay_rates:
            weighted_correct = 0.0
            total_weight = 0.0

            for cfg1, cfg2 in combinations(configs, 2):
                diff = metrics_df.loc[cfg1].values - metrics_df.loc[cfg2].values
                pred = self.model.predict(diff.reshape(1, -1))[0]

                acc1 = accuracies.get(cfg1, 0)
                acc2 = accuracies.get(cfg2, 0)
                actual = 1 if acc1 > acc2 else 0

                acc_diff = abs(acc1 - acc2)
                weight = np.exp(-decay * acc_diff)

                is_correct = pred == actual
                weighted_correct += weight * is_correct
                total_weight += weight

            results[decay] = weighted_correct / total_weight if total_weight > 0 else 0.0

        return results

    def compute_kendall_tau(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
    ) -> float:
        """
        Compute Kendall's tau between predicted and actual rankings.

        Args:
            metrics_df: DataFrame with config names as index
            accuracies: Dict mapping config names to accuracies

        Returns:
            Kendall's tau correlation coefficient
        """
        predicted = self.predict_ranking(metrics_df)
        actual = sorted(accuracies.keys(), key=lambda x: accuracies[x], reverse=True)

        # Convert to ranks
        pred_ranks = [predicted.index(cfg) for cfg in accuracies.keys()]
        actual_ranks = [actual.index(cfg) for cfg in accuracies.keys()]

        tau, _ = kendalltau(pred_ranks, actual_ranks)
        return tau

    def compute_shap_values(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
    ) -> dict[str, float]:
        """
        Compute SHAP values for feature importance interpretation.

        Args:
            metrics_df: DataFrame with config names as index
            accuracies: Dict mapping config names to accuracies

        Returns:
            Dict mapping metric names to mean absolute SHAP values
        """
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")

        import shap

        X, _ = self._create_pairwise_dataset(metrics_df, accuracies)

        explainer = shap.TreeExplainer(self.model)
        shap_values = explainer.shap_values(X)

        # Handle binary classification output
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Take positive class

        # Mean absolute SHAP values per feature
        mean_shap = np.abs(shap_values).mean(axis=0)

        return dict(zip(self._metric_names, mean_shap))

    def evaluate(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
    ) -> RankingResult:
        """
        Full evaluation of ranking model.

        Args:
            metrics_df: DataFrame with config names as index
            accuracies: Dict mapping config names to accuracies

        Returns:
            RankingResult with all evaluation metrics
        """
        kendall_tau = self.compute_kendall_tau(metrics_df, accuracies)
        weighted_accs = self.compute_weighted_accuracy(metrics_df, accuracies)
        shap_values = self.compute_shap_values(metrics_df, accuracies)
        predicted = self.predict_ranking(metrics_df)
        actual = sorted(accuracies.keys(), key=lambda x: accuracies[x], reverse=True)

        # XGBoost feature importances
        if self.model is not None:
            importances = dict(zip(self._metric_names, self.model.feature_importances_))
        else:
            importances = {}

        return RankingResult(
            kendall_tau=kendall_tau,
            weighted_accuracies=weighted_accs,
            shap_values=shap_values,
            predicted_ranking=predicted,
            actual_ranking=actual,
            feature_importances=importances,
        )


class QuickRanker:
    """
    Fast ranking without full model training.

    Uses correlation-based heuristics for rapid configuration filtering.
    Useful for initial exploration before full ranking model training.
    """

    def __init__(self):
        self._correlations: dict[str, float] = {}

    def fit(
        self,
        metrics_df: pd.DataFrame,
        accuracies: dict[str, float],
    ) -> "QuickRanker":
        """
        Compute correlations between metrics and accuracy.

        Args:
            metrics_df: DataFrame with config names as index
            accuracies: Dict mapping config names to accuracies
        """
        acc_series = pd.Series(accuracies)
        aligned_metrics = metrics_df.loc[acc_series.index]

        for col in aligned_metrics.columns:
            corr = aligned_metrics[col].corr(acc_series)
            self._correlations[col] = corr if not np.isnan(corr) else 0.0

        return self

    def get_important_metrics(self, top_k: int = 5) -> list[tuple[str, float]]:
        """
        Get metrics most correlated with accuracy.

        Args:
            top_k: Number of top metrics to return

        Returns:
            List of (metric_name, correlation) tuples
        """
        sorted_metrics = sorted(
            self._correlations.items(), key=lambda x: abs(x[1]), reverse=True
        )
        return sorted_metrics[:top_k]

    def predict_ranking(self, metrics_df: pd.DataFrame) -> list[str]:
        """
        Predict ranking using correlation-weighted score.

        Args:
            metrics_df: DataFrame with config names as index

        Returns:
            List of config names ordered from best to worst
        """
        # Compute weighted score (lower is better for distance metrics)
        scores = {}
        for cfg in metrics_df.index:
            score = 0.0
            for metric, corr in self._correlations.items():
                if metric in metrics_df.columns:
                    # Negative correlation = higher accuracy with lower metric
                    score += metrics_df.loc[cfg, metric] * (-corr)
            scores[cfg] = score

        return sorted(scores.keys(), key=lambda x: scores[x], reverse=True)
