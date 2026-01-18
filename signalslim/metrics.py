"""
Distance metrics for comparing original and downsampled signals.

Implements metrics from time domain, frequency domain, and information theory
to capture key signal characteristics affected by downsampling.
"""

import gzip
from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import signal as scipy_signal
from scipy import stats
from scipy.interpolate import interp1d


@dataclass
class MetricResult:
    """Container for metric computation results."""

    name: str
    value: float
    category: str  # 'time', 'frequency', or 'information'


class DistanceMetrics:
    """
    Compute distance metrics between original and downsampled signals.

    All metrics are designed so that lower values indicate greater similarity
    (correlations are inverted for consistency).
    """

    def __init__(self):
        self._metrics: dict[str, Callable] = {
            # Time domain
            "rmse": self.rmse,
            "nmse": self.nmse,
            "pearson_corr": self.pearson_correlation,
            "spearman_corr": self.spearman_correlation,
            "envelope_corr_pearson": self.envelope_correlation_pearson,
            "envelope_corr_spearman": self.envelope_correlation_spearman,
            "zcr_delta": self.zero_crossing_rate_delta,
            "peaks_delta": self.peaks_count_delta,
            "skewness_delta": self.skewness_delta,
            "kurtosis_delta": self.kurtosis_delta,
            # Frequency domain
            "psd_euclidean": self.psd_euclidean_distance,
            # Information theory
            "ncd": self.normalized_compression_distance,
            "jsd": self.jensen_shannon_divergence,
        }

    @staticmethod
    def _align_signals(
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> tuple[NDArray[np.floating], NDArray[np.floating]]:
        """
        Align downsampled signal to original length via interpolation.

        This enables point-wise comparison between signals of different lengths.
        """
        if len(original) == len(downsampled):
            return original, downsampled

        # Interpolate downsampled signal to match original length
        x_down = np.linspace(0, 1, len(downsampled))
        x_orig = np.linspace(0, 1, len(original))

        interpolator = interp1d(x_down, downsampled, kind="linear", fill_value="extrapolate")
        aligned = interpolator(x_orig)

        return original, aligned

    def compute_all(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> dict[str, float]:
        """
        Compute all distance metrics between original and downsampled signals.

        Args:
            original: Original signal array
            downsampled: Downsampled signal array

        Returns:
            Dictionary mapping metric names to values
        """
        results = {}
        for name, metric_fn in self._metrics.items():
            try:
                results[name] = metric_fn(original, downsampled)
            except Exception:
                results[name] = np.nan
        return results

    def compute_selected(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
        metric_names: list[str],
    ) -> dict[str, float]:
        """Compute only selected metrics."""
        results = {}
        for name in metric_names:
            if name in self._metrics:
                try:
                    results[name] = self._metrics[name](original, downsampled)
                except Exception:
                    results[name] = np.nan
        return results

    # ==================== Time Domain Metrics ====================

    def rmse(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Root Mean Squared Error between aligned signals."""
        orig, aligned = self._align_signals(original, downsampled)
        return float(np.sqrt(np.mean((orig - aligned) ** 2)))

    def nmse(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Normalized Mean Squared Error."""
        orig, aligned = self._align_signals(original, downsampled)
        numerator = np.sum((orig - aligned) ** 2)
        denominator = np.sum((orig - np.mean(orig)) ** 2)
        if denominator == 0:
            return 0.0 if numerator == 0 else np.inf
        return float(numerator / denominator)

    def pearson_correlation(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """
        Pearson correlation coefficient (inverted: lower = more similar).

        Returns 1 - correlation so that 0 indicates perfect similarity.
        """
        orig, aligned = self._align_signals(original, downsampled)
        corr, _ = stats.pearsonr(orig, aligned)
        return float(1 - corr)

    def spearman_correlation(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """
        Spearman rank correlation (inverted: lower = more similar).

        Captures monotonic relationship preservation.
        """
        orig, aligned = self._align_signals(original, downsampled)
        corr, _ = stats.spearmanr(orig, aligned)
        return float(1 - corr)

    def _hilbert_envelope(self, sig: NDArray[np.floating]) -> NDArray[np.floating]:
        """Extract signal envelope using Hilbert transform."""
        analytic = scipy_signal.hilbert(sig)
        return np.abs(analytic)

    def envelope_correlation_pearson(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Pearson correlation of signal envelopes (inverted)."""
        orig, aligned = self._align_signals(original, downsampled)
        env_orig = self._hilbert_envelope(orig)
        env_aligned = self._hilbert_envelope(aligned)
        corr, _ = stats.pearsonr(env_orig, env_aligned)
        return float(1 - corr)

    def envelope_correlation_spearman(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Spearman correlation of signal envelopes (inverted)."""
        orig, aligned = self._align_signals(original, downsampled)
        env_orig = self._hilbert_envelope(orig)
        env_aligned = self._hilbert_envelope(aligned)
        corr, _ = stats.spearmanr(env_orig, env_aligned)
        return float(1 - corr)

    @staticmethod
    def _zero_crossing_rate(sig: NDArray[np.floating]) -> float:
        """Compute zero crossing rate of a signal."""
        signs = np.sign(sig)
        signs[signs == 0] = 1  # Treat zeros as positive
        crossings = np.sum(np.abs(np.diff(signs)) > 0)
        return float(crossings / (len(sig) - 1))

    def zero_crossing_rate_delta(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Absolute difference in zero crossing rates."""
        zcr_orig = self._zero_crossing_rate(original)
        zcr_down = self._zero_crossing_rate(downsampled)
        return float(abs(zcr_orig - zcr_down))

    @staticmethod
    def _count_peaks(sig: NDArray[np.floating]) -> int:
        """Count peaks in signal using scipy."""
        peaks, _ = scipy_signal.find_peaks(sig)
        return len(peaks)

    def peaks_count_delta(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Absolute difference in peak counts, normalized by original count."""
        peaks_orig = self._count_peaks(original)
        peaks_down = self._count_peaks(downsampled)
        if peaks_orig == 0:
            return float(peaks_down)
        return float(abs(peaks_orig - peaks_down) / peaks_orig)

    def skewness_delta(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Absolute difference in skewness."""
        skew_orig = stats.skew(original)
        skew_down = stats.skew(downsampled)
        return float(abs(skew_orig - skew_down))

    def kurtosis_delta(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """Absolute difference in kurtosis."""
        kurt_orig = stats.kurtosis(original)
        kurt_down = stats.kurtosis(downsampled)
        return float(abs(kurt_orig - kurt_down))

    # ==================== Frequency Domain Metrics ====================

    def psd_euclidean_distance(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
        nperseg: int = 256,
    ) -> float:
        """
        Euclidean distance between normalized Power Spectral Densities.

        PSDs are estimated using Welch's method and normalized for comparison.
        """
        # Compute PSDs
        f_orig, psd_orig = scipy_signal.welch(original, nperseg=min(nperseg, len(original) // 4))
        f_down, psd_down = scipy_signal.welch(
            downsampled, nperseg=min(nperseg, len(downsampled) // 4)
        )

        # Normalize PSDs
        psd_orig = psd_orig / np.sum(psd_orig) if np.sum(psd_orig) > 0 else psd_orig
        psd_down = psd_down / np.sum(psd_down) if np.sum(psd_down) > 0 else psd_down

        # Align to same frequency resolution
        n_freq = min(len(psd_orig), len(psd_down))
        psd_orig = psd_orig[:n_freq]
        psd_down = psd_down[:n_freq]

        return float(np.sqrt(np.sum((psd_orig - psd_down) ** 2)))

    # ==================== Information Theory Metrics ====================

    def normalized_compression_distance(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
    ) -> float:
        """
        Normalized Compression Distance using gzip.

        Approximates Kolmogorov complexity to measure information similarity.
        NCD(x,y) = (Z(xy) - min(Z(x), Z(y))) / max(Z(x), Z(y))
        """

        def compress_size(data: NDArray) -> int:
            # Convert to bytes for compression
            byte_data = data.astype(np.float32).tobytes()
            return len(gzip.compress(byte_data))

        # Align signals for concatenation
        orig, aligned = self._align_signals(original, downsampled)

        z_x = compress_size(orig)
        z_y = compress_size(aligned)
        z_xy = compress_size(np.concatenate([orig, aligned]))

        max_z = max(z_x, z_y)
        if max_z == 0:
            return 0.0

        return float((z_xy - min(z_x, z_y)) / max_z)

    def jensen_shannon_divergence(
        self,
        original: NDArray[np.floating],
        downsampled: NDArray[np.floating],
        n_bins: int = 50,
    ) -> float:
        """
        Jensen-Shannon Divergence between signal distributions.

        JSD is a symmetric measure of distribution similarity.
        """
        # Align signals
        orig, aligned = self._align_signals(original, downsampled)

        # Create histograms with same bins
        min_val = min(orig.min(), aligned.min())
        max_val = max(orig.max(), aligned.max())
        bins = np.linspace(min_val, max_val, n_bins + 1)

        p, _ = np.histogram(orig, bins=bins, density=True)
        q, _ = np.histogram(aligned, bins=bins, density=True)

        # Add small epsilon to avoid log(0)
        eps = 1e-10
        p = p + eps
        q = q + eps

        # Normalize
        p = p / p.sum()
        q = q / q.sum()

        # Compute JSD
        m = 0.5 * (p + q)
        jsd = 0.5 * (stats.entropy(p, m) + stats.entropy(q, m))

        return float(jsd)

    @property
    def available_metrics(self) -> list[str]:
        """List of available metric names."""
        return list(self._metrics.keys())

    @property
    def time_domain_metrics(self) -> list[str]:
        """List of time domain metric names."""
        return [
            "rmse",
            "nmse",
            "pearson_corr",
            "spearman_corr",
            "envelope_corr_pearson",
            "envelope_corr_spearman",
            "zcr_delta",
            "peaks_delta",
            "skewness_delta",
            "kurtosis_delta",
        ]

    @property
    def frequency_domain_metrics(self) -> list[str]:
        """List of frequency domain metric names."""
        return ["psd_euclidean"]

    @property
    def information_metrics(self) -> list[str]:
        """List of information theory metric names."""
        return ["ncd", "jsd"]
