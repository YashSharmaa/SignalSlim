"""
High-performance downsampling algorithms for time series data.

Implements multiple downsampling strategies optimized for preserving signal characteristics:
- Decimate: Standard decimation with anti-aliasing filter
- MinMax: Preserves amplitude extremes
- M4: Four-point selection (min, max, first, last)
- LTTB: Largest Triangle Three Buckets - shape-preserving
- MinMaxLTTB: Hybrid approach combining MinMax pre-selection with LTTB
"""

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import signal


class DownsampleMethod(Enum):
    """Available downsampling algorithms."""

    DECIMATE = "decimate"
    MINMAX = "minmax"
    M4 = "m4"
    LTTB = "lttb"
    MINMAX_LTTB = "minmax_lttb"


@dataclass
class DownsampleConfig:
    """Configuration for a downsampling operation."""

    method: DownsampleMethod
    factor: int

    def __post_init__(self):
        if self.factor < 1:
            raise ValueError(f"Downsampling factor must be >= 1, got {self.factor}")

    @property
    def name(self) -> str:
        return f"{self.method.value}_f{self.factor}"


class Downsampler:
    """
    High-performance downsampler supporting multiple algorithms.

    Uses tsdownsample when available for optimized implementations,
    falls back to pure NumPy/SciPy implementations otherwise.
    """

    def __init__(self, use_native: bool = True):
        """
        Initialize downsampler.

        Args:
            use_native: If True, attempt to use tsdownsample library for
                       optimized implementations. Falls back to pure Python if unavailable.
        """
        self._use_native = use_native
        self._native_available = False
        self._native_downsamplers = {}

        if use_native:
            self._try_load_native()

    def _try_load_native(self) -> None:
        """Attempt to load tsdownsample library."""
        try:
            from tsdownsample import (
                MinMaxDownsampler,
                M4Downsampler,
                LTTBDownsampler,
                MinMaxLTTBDownsampler,
            )

            self._native_downsamplers = {
                DownsampleMethod.MINMAX: MinMaxDownsampler(),
                DownsampleMethod.M4: M4Downsampler(),
                DownsampleMethod.LTTB: LTTBDownsampler(),
                DownsampleMethod.MINMAX_LTTB: MinMaxLTTBDownsampler(),
            }
            self._native_available = True
        except ImportError:
            self._native_available = False

    def downsample(
        self,
        signal_data: NDArray[np.floating],
        config: DownsampleConfig,
    ) -> NDArray[np.floating]:
        """
        Downsample a signal using the specified configuration.

        Args:
            signal_data: 1D array of signal values
            config: Downsampling configuration specifying method and factor

        Returns:
            Downsampled signal array
        """
        if config.factor == 1:
            return signal_data.copy()

        method = config.method
        factor = config.factor

        if method == DownsampleMethod.DECIMATE:
            return self._decimate(signal_data, factor)

        if self._native_available and method in self._native_downsamplers:
            return self._native_downsample(signal_data, method, factor)

        # Fallback to pure Python implementations
        dispatch = {
            DownsampleMethod.MINMAX: self._minmax,
            DownsampleMethod.M4: self._m4,
            DownsampleMethod.LTTB: self._lttb,
            DownsampleMethod.MINMAX_LTTB: self._minmax_lttb,
        }
        return dispatch[method](signal_data, factor)

    def _native_downsample(
        self,
        signal_data: NDArray[np.floating],
        method: DownsampleMethod,
        factor: int,
    ) -> NDArray[np.floating]:
        """Use tsdownsample for optimized downsampling."""
        n_out = len(signal_data) // factor
        if n_out < 2:
            n_out = 2

        downsampler = self._native_downsamplers[method]
        indices = downsampler.downsample(signal_data, n_out=n_out)
        return signal_data[indices]

    def _decimate(
        self,
        signal_data: NDArray[np.floating],
        factor: int,
    ) -> NDArray[np.floating]:
        """Standard decimation with anti-aliasing FIR filter."""
        return signal.decimate(signal_data, factor, ftype="fir", zero_phase=True)

    def _minmax(
        self,
        signal_data: NDArray[np.floating],
        factor: int,
    ) -> NDArray[np.floating]:
        """MinMax downsampling - preserves amplitude extremes per bucket."""
        n = len(signal_data)
        n_buckets = n // factor

        if n_buckets < 1:
            return np.array([signal_data.min(), signal_data.max()])

        result = []
        for i in range(n_buckets):
            start = i * factor
            end = min(start + factor, n)
            bucket = signal_data[start:end]
            result.extend([bucket.min(), bucket.max()])

        return np.array(result)

    def _m4(
        self,
        signal_data: NDArray[np.floating],
        factor: int,
    ) -> NDArray[np.floating]:
        """
        M4 downsampling - selects first, last, min, max per bucket.

        Designed to avoid pixel representation errors in visualization
        by ensuring accurate connections between groups.
        """
        n = len(signal_data)
        # M4 needs larger buckets since it selects 4 points
        bucket_size = factor * 2
        n_buckets = n // bucket_size

        if n_buckets < 1:
            return np.array([
                signal_data[0],
                signal_data.min(),
                signal_data.max(),
                signal_data[-1],
            ])

        result = []
        for i in range(n_buckets):
            start = i * bucket_size
            end = min(start + bucket_size, n)
            bucket = signal_data[start:end]

            first = bucket[0]
            last = bucket[-1]
            min_val = bucket.min()
            max_val = bucket.max()

            # Add unique values only, preserving order
            points = [first]
            if min_val != first:
                points.append(min_val)
            if max_val != first and max_val != min_val:
                points.append(max_val)
            if last != first and last != min_val and last != max_val:
                points.append(last)

            result.extend(points)

        return np.array(result)

    def _lttb(
        self,
        signal_data: NDArray[np.floating],
        factor: int,
    ) -> NDArray[np.floating]:
        """
        Largest Triangle Three Buckets downsampling.

        Selects points that maximize the effective area (triangle area formed
        by the point, previous selected point, and next bucket average).
        Superior shape preservation for visualization.
        """
        n = len(signal_data)
        n_out = n // factor

        if n_out >= n:
            return signal_data.copy()
        if n_out < 3:
            return np.array([signal_data[0], signal_data[-1]])

        # Always include first and last points
        result_indices = [0]

        # Bucket size for middle buckets
        bucket_size = (n - 2) / (n_out - 2)

        for i in range(1, n_out - 1):
            # Current bucket range
            bucket_start = int((i - 1) * bucket_size) + 1
            bucket_end = int(i * bucket_size) + 1

            # Next bucket range for average calculation
            next_start = int(i * bucket_size) + 1
            next_end = int((i + 1) * bucket_size) + 1
            next_end = min(next_end, n)

            # Average of next bucket
            next_avg_x = (next_start + next_end - 1) / 2
            next_avg_y = np.mean(signal_data[next_start:next_end])

            # Previous selected point
            prev_idx = result_indices[-1]
            prev_x = prev_idx
            prev_y = signal_data[prev_idx]

            # Find point in current bucket that maximizes triangle area
            max_area = -1
            max_idx = bucket_start

            for j in range(bucket_start, min(bucket_end, n)):
                # Triangle area using cross product
                area = abs(
                    (prev_x - next_avg_x) * (signal_data[j] - prev_y)
                    - (prev_x - j) * (next_avg_y - prev_y)
                )
                if area > max_area:
                    max_area = area
                    max_idx = j

            result_indices.append(max_idx)

        result_indices.append(n - 1)
        return signal_data[result_indices]

    def _minmax_lttb(
        self,
        signal_data: NDArray[np.floating],
        factor: int,
        preselect_ratio: int = 4,
    ) -> NDArray[np.floating]:
        """
        MinMaxLTTB - Hybrid approach for efficient shape preservation.

        Pre-selects points using MinMax, then applies LTTB for final selection.
        Reduces LTTB computational cost while maintaining shape fidelity.
        """
        # First pass: MinMax pre-selection
        preselect_factor = max(1, factor // preselect_ratio)
        preselected = self._minmax(signal_data, preselect_factor)

        # Second pass: LTTB on pre-selected data
        lttb_factor = max(1, len(preselected) // (len(signal_data) // factor))
        return self._lttb(preselected, lttb_factor)

    def batch_downsample(
        self,
        signals: list[NDArray[np.floating]],
        config: DownsampleConfig,
        n_jobs: int = -1,
    ) -> list[NDArray[np.floating]]:
        """
        Downsample multiple signals in parallel.

        Args:
            signals: List of 1D signal arrays
            config: Downsampling configuration
            n_jobs: Number of parallel jobs (-1 for all CPUs)

        Returns:
            List of downsampled signal arrays
        """
        from joblib import Parallel, delayed

        return Parallel(n_jobs=n_jobs)(
            delayed(self.downsample)(sig, config) for sig in signals
        )


def get_all_configs(
    factors: list[int] | None = None,
    methods: list[DownsampleMethod] | None = None,
) -> list[DownsampleConfig]:
    """
    Generate all combinations of downsampling configurations.

    Args:
        factors: List of downsampling factors. Defaults to [2, 5, 10, 15, ..., 100, 200, 500, 1000]
        methods: List of methods to include. Defaults to all methods.

    Returns:
        List of DownsampleConfig objects
    """
    if factors is None:
        factors = [2, 5] + list(range(10, 101, 5)) + [200, 300, 400, 500, 1000]

    if methods is None:
        methods = list(DownsampleMethod)

    return [
        DownsampleConfig(method=method, factor=factor)
        for method in methods
        for factor in factors
    ]
