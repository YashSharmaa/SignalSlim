"""
SignalSlim Workflow: End-to-end downsampling evaluation pipeline.

Orchestrates the complete workflow:
1. Apply downsampling configurations to signals
2. Compute distance metrics
3. Run classification pipeline
4. Train ranking model
5. Generate analysis and visualizations
"""

import json
import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from tqdm import tqdm
from joblib import Parallel, delayed

from signalslim.downsampling import (
    Downsampler,
    DownsampleConfig,
    DownsampleMethod,
    get_all_configs,
)
from signalslim.metrics import DistanceMetrics
from signalslim.classification import ClassificationPipeline, ClassificationResult
from signalslim.ranking import RankingModel, RankingResult


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class WorkflowConfig:
    """Configuration for the SignalSlim workflow."""

    # Downsampling
    factors: list[int] = field(
        default_factory=lambda: [2, 5, 10, 15, 20, 25, 30, 40, 50, 75, 100]
    )
    methods: list[DownsampleMethod] = field(default_factory=lambda: list(DownsampleMethod))

    # Classification
    n_folds: int = 10
    n_estimators: int = 200
    boruta_max_iter: int = 50

    # Ranking
    ranking_n_estimators: int = 100

    # Computation
    n_jobs: int = -1
    random_state: int = 42

    # Output
    output_dir: str = "./signalslim_output"


@dataclass
class WorkflowResults:
    """Complete results from SignalSlim workflow."""

    # Per-configuration results
    classification_results: dict[str, ClassificationResult]
    metrics_df: pd.DataFrame
    extraction_times: dict[str, float]

    # Ranking analysis
    ranking_result: RankingResult | None

    # Summary
    best_config: str
    pareto_configs: list[str]
    critical_factors: dict[str, int]
    speedup_summary: dict[str, float]

    def to_dict(self) -> dict:
        """Convert to JSON-serializable dictionary."""
        return {
            "classification_accuracies": {
                k: v.accuracy for k, v in self.classification_results.items()
            },
            "extraction_times": self.extraction_times,
            "best_config": self.best_config,
            "pareto_configs": self.pareto_configs,
            "critical_factors": self.critical_factors,
            "speedup_summary": self.speedup_summary,
            "ranking_kendall_tau": self.ranking_result.kendall_tau if self.ranking_result else None,
        }

    def save(self, filepath: str) -> None:
        """Save results to JSON file."""
        with open(filepath, "w") as f:
            json.dump(self.to_dict(), f, indent=2)


class SignalSlimWorkflow:
    """
    Main workflow for evaluating downsampling effects on time series.

    Implements the complete five-step workflow:
    1. Downsample - Apply configurations to all signals
    2. Compute Metrics - Calculate distance metrics
    3. Classify - Run ML pipeline on each configuration
    4. Rank - Train ranking model with SHAP analysis
    5. Analyze - Compare feature spaces and costs
    """

    def __init__(self, config: WorkflowConfig | None = None):
        """
        Initialize workflow.

        Args:
            config: Workflow configuration. Uses defaults if not provided.
        """
        self.config = config or WorkflowConfig()
        self.downsampler = Downsampler()
        self.metrics_calculator = DistanceMetrics()

        self._configs: list[DownsampleConfig] = []
        self._original_signals: list[NDArray] = []
        self._labels: NDArray | None = None

    def run(
        self,
        signals: list[NDArray[np.floating]],
        labels: NDArray,
        run_classification: bool = True,
        run_ranking: bool = True,
        verbose: bool = True,
    ) -> WorkflowResults:
        """
        Execute the complete workflow.

        Args:
            signals: List of 1D signal arrays
            labels: Array of class labels
            run_classification: Whether to run full classification pipeline
            run_ranking: Whether to train ranking model
            verbose: Whether to print progress

        Returns:
            WorkflowResults with all analysis outputs
        """
        self._original_signals = signals
        self._labels = labels
        self._configs = get_all_configs(self.config.factors, self.config.methods)

        if verbose:
            logger.info(f"Starting SignalSlim workflow with {len(signals)} signals")
            logger.info(f"Testing {len(self._configs)} configurations")

        # Step 1 & 2: Downsample and compute metrics
        metrics_df = self._compute_all_metrics(verbose)

        # Step 3: Classification
        classification_results = {}
        extraction_times = {}

        if run_classification:
            classification_results, extraction_times = self._run_classification(verbose)

        # Step 4: Ranking
        ranking_result = None
        if run_ranking and classification_results:
            ranking_result = self._train_ranking_model(
                metrics_df, classification_results, verbose
            )

        # Step 5: Analysis
        results = self._analyze_results(
            classification_results,
            metrics_df,
            extraction_times,
            ranking_result,
        )

        # Save outputs
        self._save_outputs(results)

        return results

    def _compute_all_metrics(self, verbose: bool) -> pd.DataFrame:
        """Compute distance metrics for all configurations."""
        if verbose:
            logger.info("Computing distance metrics...")

        all_metrics = []

        configs_iter = tqdm(self._configs, desc="Computing metrics") if verbose else self._configs

        for config in configs_iter:
            # Downsample all signals
            downsampled = self.downsampler.batch_downsample(
                self._original_signals, config, n_jobs=self.config.n_jobs
            )

            # Compute metrics for each signal pair and average
            config_metrics = []
            for orig, down in zip(self._original_signals, downsampled):
                metrics = self.metrics_calculator.compute_all(orig, down)
                config_metrics.append(metrics)

            # Average across signals
            avg_metrics = {}
            metric_names = config_metrics[0].keys()
            for name in metric_names:
                values = [m[name] for m in config_metrics if not np.isnan(m[name])]
                avg_metrics[name] = np.mean(values) if values else np.nan

            avg_metrics["config"] = config.name
            all_metrics.append(avg_metrics)

        df = pd.DataFrame(all_metrics).set_index("config")
        return df

    def _run_classification(
        self,
        verbose: bool,
    ) -> tuple[dict[str, ClassificationResult], dict[str, float]]:
        """Run classification pipeline for all configurations."""
        if verbose:
            logger.info("Running classification pipeline...")

        pipeline = ClassificationPipeline(
            n_folds=self.config.n_folds,
            n_estimators=self.config.n_estimators,
            boruta_max_iter=self.config.boruta_max_iter,
            random_state=self.config.random_state,
            n_jobs=self.config.n_jobs,
        )

        results = {}
        extraction_times = {}

        # First, run on original data
        if verbose:
            logger.info("Classifying original signals...")

        orig_result = pipeline.run(self._original_signals, self._labels)
        results["original"] = orig_result
        extraction_times["original"] = orig_result.feature_extraction_time

        # Then run on each configuration
        configs_iter = (
            tqdm(self._configs, desc="Classifying") if verbose else self._configs
        )

        for config in configs_iter:
            downsampled = self.downsampler.batch_downsample(
                self._original_signals, config, n_jobs=self.config.n_jobs
            )

            try:
                result = pipeline.run(downsampled, self._labels)
                results[config.name] = result
                extraction_times[config.name] = result.feature_extraction_time
            except Exception as e:
                if verbose:
                    logger.warning(f"Classification failed for {config.name}: {e}")

        return results, extraction_times

    def _train_ranking_model(
        self,
        metrics_df: pd.DataFrame,
        classification_results: dict[str, ClassificationResult],
        verbose: bool,
    ) -> RankingResult:
        """Train ranking model and compute SHAP values."""
        if verbose:
            logger.info("Training ranking model...")

        # Prepare accuracies dict
        accuracies = {k: v.accuracy for k, v in classification_results.items()}

        # Align metrics with classification results
        common_configs = set(metrics_df.index) & set(accuracies.keys())
        metrics_aligned = metrics_df.loc[list(common_configs)]
        accuracies_aligned = {k: accuracies[k] for k in common_configs}

        # Train model
        model = RankingModel(
            n_estimators=self.config.ranking_n_estimators,
            random_state=self.config.random_state,
        )

        model.fit(metrics_aligned, accuracies_aligned)
        result = model.evaluate(metrics_aligned, accuracies_aligned)

        if verbose:
            logger.info(f"Ranking model Kendall's tau: {result.kendall_tau:.3f}")

        return result

    def _analyze_results(
        self,
        classification_results: dict[str, ClassificationResult],
        metrics_df: pd.DataFrame,
        extraction_times: dict[str, float],
        ranking_result: RankingResult | None,
    ) -> WorkflowResults:
        """Analyze results and compute summary statistics."""
        # Best config by accuracy
        if classification_results:
            best_config = max(
                classification_results.keys(),
                key=lambda k: classification_results[k].accuracy,
            )
        else:
            best_config = "original"

        # Find Pareto-optimal configurations
        pareto_configs = self._find_pareto_configs(classification_results, extraction_times)

        # Compute critical factors
        critical_factors = self._compute_critical_factors(classification_results)

        # Speedup summary
        speedup_summary = {}
        if "original" in extraction_times:
            orig_time = extraction_times["original"]
            for k, t in extraction_times.items():
                if t > 0:
                    speedup_summary[k] = orig_time / t

        return WorkflowResults(
            classification_results=classification_results,
            metrics_df=metrics_df,
            extraction_times=extraction_times,
            ranking_result=ranking_result,
            best_config=best_config,
            pareto_configs=pareto_configs,
            critical_factors=critical_factors,
            speedup_summary=speedup_summary,
        )

    def _find_pareto_configs(
        self,
        classification_results: dict[str, ClassificationResult],
        extraction_times: dict[str, float],
    ) -> list[str]:
        """Find Pareto-optimal configurations (time vs accuracy)."""
        if not classification_results or not extraction_times:
            return []

        configs = list(set(classification_results.keys()) & set(extraction_times.keys()))
        times = [extraction_times[c] for c in configs]
        accs = [classification_results[c].accuracy for c in configs]

        pareto = []
        for i, (cfg, t, a) in enumerate(zip(configs, times, accs)):
            is_dominated = False
            for j, (t2, a2) in enumerate(zip(times, accs)):
                if i != j and t2 <= t and a2 >= a and (t2 < t or a2 > a):
                    is_dominated = True
                    break
            if not is_dominated:
                pareto.append(cfg)

        return pareto

    def _compute_critical_factors(
        self,
        classification_results: dict[str, ClassificationResult],
    ) -> dict[str, int]:
        """Compute critical factor for each method."""
        if "original" not in classification_results:
            return {}

        orig_acc = classification_results["original"].accuracy
        orig_std = classification_results["original"].accuracy_std
        threshold = orig_acc - 2 * orig_std  # 95% confidence

        critical = {}
        for method in DownsampleMethod:
            method_results = [
                (int(k.split("_f")[1]), v.accuracy)
                for k, v in classification_results.items()
                if k.startswith(method.value) and "_f" in k
            ]
            method_results.sort(key=lambda x: x[0])

            for factor, acc in method_results:
                if acc < threshold:
                    critical[method.value] = factor
                    break

        return critical

    def _save_outputs(self, results: WorkflowResults) -> None:
        """Save results to output directory."""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save summary JSON
        results.save(str(output_dir / "results_summary.json"))

        # Save metrics DataFrame
        results.metrics_df.to_csv(str(output_dir / "metrics.csv"))

        logger.info(f"Results saved to {output_dir}")


def quick_evaluate(
    signals: list[NDArray[np.floating]],
    labels: NDArray,
    factors: list[int] | None = None,
    methods: list[DownsampleMethod] | None = None,
) -> dict[str, float]:
    """
    Quick evaluation of downsampling configurations.

    Runs a lightweight evaluation without full classification pipeline.
    Useful for rapid exploration of configuration space.

    Args:
        signals: List of 1D signal arrays
        labels: Class labels
        factors: Downsampling factors to test
        methods: Downsampling methods to test

    Returns:
        Dict mapping config names to estimated quality scores
    """
    from signalslim.classification import FastClassificationPipeline

    if factors is None:
        factors = [2, 5, 10, 20, 50]
    if methods is None:
        methods = [DownsampleMethod.LTTB, DownsampleMethod.DECIMATE]

    downsampler = Downsampler()
    pipeline = FastClassificationPipeline()

    results = {}

    # Original baseline
    orig_result = pipeline.run(signals, labels)
    results["original"] = orig_result.accuracy

    configs = get_all_configs(factors, methods)
    for config in configs:
        downsampled = downsampler.batch_downsample(signals, config)
        result = pipeline.run(downsampled, labels)
        results[config.name] = result.accuracy

    return results
