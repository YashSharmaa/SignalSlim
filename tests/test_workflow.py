"""Tests for workflow module."""

import numpy as np
import pytest

from signalslim.workflow import SignalSlimWorkflow, WorkflowConfig, quick_evaluate
from signalslim.downsampling import DownsampleMethod


@pytest.fixture
def sample_data():
    """Generate sample data for workflow testing."""
    np.random.seed(42)
    n_signals = 30
    signal_length = 2000

    signals = []
    labels = []

    for i in range(n_signals):
        t = np.linspace(0, 1, signal_length)
        if i % 2 == 0:
            sig = np.sin(2 * np.pi * 5 * t) + 0.2 * np.random.randn(signal_length)
            labels.append(0)
        else:
            sig = np.sin(2 * np.pi * 15 * t) + 0.2 * np.random.randn(signal_length)
            labels.append(1)
        signals.append(sig.astype(np.float64))

    return signals, np.array(labels)


class TestWorkflowConfig:
    def test_default_config(self):
        config = WorkflowConfig()
        assert len(config.factors) > 0
        assert len(config.methods) == len(DownsampleMethod)
        assert config.n_folds == 10

    def test_custom_config(self):
        config = WorkflowConfig(
            factors=[2, 5],
            methods=[DownsampleMethod.LTTB],
            n_folds=5,
        )
        assert config.factors == [2, 5]
        assert config.methods == [DownsampleMethod.LTTB]
        assert config.n_folds == 5


class TestQuickEvaluate:
    def test_quick_evaluate(self, sample_data):
        signals, labels = sample_data

        results = quick_evaluate(
            signals,
            labels,
            factors=[2, 5],
            methods=[DownsampleMethod.LTTB],
        )

        assert "original" in results
        assert "lttb_f2" in results
        assert "lttb_f5" in results

        # All results should be valid accuracies
        for acc in results.values():
            assert 0 <= acc <= 1


class TestSignalSlimWorkflow:
    def test_workflow_metrics_only(self, sample_data, tmp_path):
        signals, labels = sample_data

        config = WorkflowConfig(
            factors=[2, 5],
            methods=[DownsampleMethod.LTTB],
            output_dir=str(tmp_path),
        )

        workflow = SignalSlimWorkflow(config)

        # Run without classification for speed
        results = workflow.run(
            signals,
            labels,
            run_classification=False,
            run_ranking=False,
            verbose=False,
        )

        assert results.metrics_df is not None
        assert len(results.metrics_df) == 2  # 2 configs

    def test_workflow_full(self, sample_data, tmp_path):
        signals, labels = sample_data

        config = WorkflowConfig(
            factors=[5],
            methods=[DownsampleMethod.LTTB],
            n_folds=3,
            n_estimators=50,
            boruta_max_iter=10,
            output_dir=str(tmp_path),
        )

        workflow = SignalSlimWorkflow(config)
        results = workflow.run(
            signals,
            labels,
            run_classification=True,
            run_ranking=False,
            verbose=False,
        )

        assert "original" in results.classification_results
        assert "lttb_f5" in results.classification_results
        assert results.best_config in results.classification_results

    def test_results_save(self, sample_data, tmp_path):
        signals, labels = sample_data

        config = WorkflowConfig(
            factors=[5],
            methods=[DownsampleMethod.LTTB],
            n_folds=3,
            output_dir=str(tmp_path),
        )

        workflow = SignalSlimWorkflow(config)
        results = workflow.run(
            signals,
            labels,
            run_classification=False,
            verbose=False,
        )

        # Check output files
        assert (tmp_path / "results_summary.json").exists()
        assert (tmp_path / "metrics.csv").exists()
