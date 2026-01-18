"""Tests for distance metrics module."""

import numpy as np
import pytest

from signalslim.metrics import DistanceMetrics


@pytest.fixture
def metrics():
    """Create metrics calculator instance."""
    return DistanceMetrics()


@pytest.fixture
def identical_signals():
    """Generate identical signals for testing."""
    np.random.seed(42)
    signal = np.sin(2 * np.pi * 10 * np.linspace(0, 1, 1000))
    return signal.astype(np.float64), signal.copy().astype(np.float64)


@pytest.fixture
def different_signals():
    """Generate different signals for testing."""
    np.random.seed(42)
    t = np.linspace(0, 1, 1000)
    signal1 = np.sin(2 * np.pi * 5 * t).astype(np.float64)
    signal2 = np.sin(2 * np.pi * 10 * t).astype(np.float64)
    return signal1, signal2


class TestDistanceMetrics:
    def test_rmse_identical(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.rmse(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_rmse_different(self, metrics, different_signals):
        sig1, sig2 = different_signals
        result = metrics.rmse(sig1, sig2)
        assert result > 0

    def test_nmse_identical(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.nmse(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_pearson_identical(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.pearson_correlation(sig1, sig2)
        # Inverted: 0 means perfect correlation
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_spearman_identical(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.spearman_correlation(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_envelope_correlation(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.envelope_correlation_pearson(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_zcr_delta(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.zero_crossing_rate_delta(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_peaks_delta(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.peaks_count_delta(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-10)

    def test_psd_euclidean_identical(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.psd_euclidean_distance(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_jsd_identical(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        result = metrics.jensen_shannon_divergence(sig1, sig2)
        assert result == pytest.approx(0.0, abs=1e-6)

    def test_compute_all(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        results = metrics.compute_all(sig1, sig2)

        assert isinstance(results, dict)
        assert len(results) == len(metrics.available_metrics)
        assert all(k in results for k in metrics.available_metrics)

    def test_compute_selected(self, metrics, identical_signals):
        sig1, sig2 = identical_signals
        selected = ["rmse", "pearson_corr"]
        results = metrics.compute_selected(sig1, sig2, selected)

        assert len(results) == 2
        assert "rmse" in results
        assert "pearson_corr" in results

    def test_different_lengths(self, metrics):
        """Test that metrics handle different length signals via interpolation."""
        sig1 = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 1000)).astype(np.float64)
        sig2 = np.sin(2 * np.pi * 5 * np.linspace(0, 1, 500)).astype(np.float64)

        result = metrics.rmse(sig1, sig2)
        # Should work without error and return reasonable value
        assert result > 0
        assert not np.isnan(result)

    def test_available_metrics(self, metrics):
        available = metrics.available_metrics
        assert "rmse" in available
        assert "pearson_corr" in available
        assert "psd_euclidean" in available
        assert "jsd" in available
