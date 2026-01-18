"""Tests for downsampling module."""

import numpy as np
import pytest

from signalslim.downsampling import (
    Downsampler,
    DownsampleConfig,
    DownsampleMethod,
    get_all_configs,
)


@pytest.fixture
def sample_signal():
    """Generate a sample signal for testing."""
    np.random.seed(42)
    t = np.linspace(0, 1, 10000)
    signal = np.sin(2 * np.pi * 10 * t) + 0.1 * np.random.randn(len(t))
    return signal.astype(np.float64)


@pytest.fixture
def downsampler():
    """Create downsampler instance."""
    return Downsampler(use_native=False)


class TestDownsampleConfig:
    def test_config_creation(self):
        config = DownsampleConfig(method=DownsampleMethod.LTTB, factor=10)
        assert config.method == DownsampleMethod.LTTB
        assert config.factor == 10
        assert config.name == "lttb_f10"

    def test_invalid_factor(self):
        with pytest.raises(ValueError):
            DownsampleConfig(method=DownsampleMethod.LTTB, factor=0)


class TestDownsampler:
    def test_decimate(self, downsampler, sample_signal):
        config = DownsampleConfig(method=DownsampleMethod.DECIMATE, factor=10)
        result = downsampler.downsample(sample_signal, config)

        assert len(result) == len(sample_signal) // 10
        assert result.dtype == sample_signal.dtype

    def test_minmax(self, downsampler, sample_signal):
        config = DownsampleConfig(method=DownsampleMethod.MINMAX, factor=10)
        result = downsampler.downsample(sample_signal, config)

        # MinMax returns 2 points per bucket
        expected_len = (len(sample_signal) // 10) * 2
        assert len(result) == expected_len

    def test_m4(self, downsampler, sample_signal):
        config = DownsampleConfig(method=DownsampleMethod.M4, factor=10)
        result = downsampler.downsample(sample_signal, config)

        # M4 returns up to 4 points per bucket (with 2x bucket size)
        assert len(result) > 0
        assert len(result) < len(sample_signal)

    def test_lttb(self, downsampler, sample_signal):
        config = DownsampleConfig(method=DownsampleMethod.LTTB, factor=10)
        result = downsampler.downsample(sample_signal, config)

        expected_len = len(sample_signal) // 10
        assert len(result) == expected_len

    def test_minmax_lttb(self, downsampler, sample_signal):
        config = DownsampleConfig(method=DownsampleMethod.MINMAX_LTTB, factor=10)
        result = downsampler.downsample(sample_signal, config)

        assert len(result) > 0
        assert len(result) < len(sample_signal)

    def test_factor_1_returns_copy(self, downsampler, sample_signal):
        config = DownsampleConfig(method=DownsampleMethod.LTTB, factor=1)
        result = downsampler.downsample(sample_signal, config)

        np.testing.assert_array_equal(result, sample_signal)

    def test_batch_downsample(self, downsampler, sample_signal):
        signals = [sample_signal.copy() for _ in range(5)]
        config = DownsampleConfig(method=DownsampleMethod.LTTB, factor=10)

        results = downsampler.batch_downsample(signals, config, n_jobs=1)

        assert len(results) == 5
        for result in results:
            assert len(result) == len(sample_signal) // 10


class TestGetAllConfigs:
    def test_default_configs(self):
        configs = get_all_configs()

        assert len(configs) > 0
        assert all(isinstance(c, DownsampleConfig) for c in configs)

    def test_custom_factors(self):
        configs = get_all_configs(factors=[2, 5, 10])

        factors = {c.factor for c in configs}
        assert factors == {2, 5, 10}

    def test_custom_methods(self):
        configs = get_all_configs(methods=[DownsampleMethod.LTTB])

        methods = {c.method for c in configs}
        assert methods == {DownsampleMethod.LTTB}
