"""
Basic SignalSlim usage example.

Demonstrates the core workflow with synthetic data.
"""

import numpy as np
import matplotlib.pyplot as plt

from signalslim import (
    Downsampler,
    DownsampleConfig,
    DistanceMetrics,
    SignalSlimWorkflow,
)
from signalslim.downsampling import DownsampleMethod, get_all_configs
from signalslim.workflow import WorkflowConfig, quick_evaluate


def generate_sample_signal(n_samples: int = 10000) -> np.ndarray:
    """Generate a synthetic signal with multiple frequency components."""
    t = np.linspace(0, 1, n_samples)

    # Base frequency
    signal = np.sin(2 * np.pi * 5 * t)

    # Higher frequency component
    signal += 0.5 * np.sin(2 * np.pi * 50 * t)

    # Sharp transients (like MUAPs)
    for i in range(5):
        loc = np.random.randint(100, n_samples - 100)
        width = np.random.randint(10, 30)
        amplitude = np.random.uniform(1, 3)
        transient = amplitude * np.exp(-((np.arange(n_samples) - loc) ** 2) / (2 * width**2))
        signal += transient

    # Noise
    signal += 0.1 * np.random.randn(n_samples)

    return signal.astype(np.float64)


def example_downsampling():
    """Demonstrate different downsampling methods on a single signal."""
    print("Example 1: Comparing Downsampling Methods")
    print("=" * 50)

    # Generate signal
    signal = generate_sample_signal(10000)
    print(f"Original signal length: {len(signal)}")

    # Initialize downsampler
    downsampler = Downsampler()

    # Test different methods
    methods = [
        DownsampleMethod.DECIMATE,
        DownsampleMethod.MINMAX,
        DownsampleMethod.LTTB,
    ]
    factor = 20

    fig, axes = plt.subplots(len(methods) + 1, 1, figsize=(12, 10))

    # Plot original
    axes[0].plot(signal[:1000], "k-", linewidth=0.5)
    axes[0].set_title("Original Signal")
    axes[0].set_ylabel("Amplitude")

    # Plot each method
    for ax, method in zip(axes[1:], methods):
        config = DownsampleConfig(method=method, factor=factor)
        downsampled = downsampler.downsample(signal, config)

        print(f"{method.value}: {len(signal)} -> {len(downsampled)} samples")

        # Plot downsampled (interpolated for comparison)
        x_down = np.linspace(0, 999, len(downsampled[: 1000 // factor]))
        ax.plot(x_down, downsampled[: 1000 // factor], "b-", linewidth=0.8, label=method.value)
        ax.plot(signal[:1000], "k-", linewidth=0.2, alpha=0.3, label="Original")
        ax.set_title(f"{method.value} (factor={factor})")
        ax.set_ylabel("Amplitude")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Sample Index")
    plt.tight_layout()
    plt.savefig("downsampling_comparison.png", dpi=150)
    print("\nSaved: downsampling_comparison.png")
    plt.close()


def example_metrics():
    """Demonstrate distance metric computation."""
    print("\nExample 2: Distance Metrics")
    print("=" * 50)

    signal = generate_sample_signal(10000)
    downsampler = Downsampler()
    metrics = DistanceMetrics()

    # Compare metrics across methods
    factor = 10
    results = {}

    for method in DownsampleMethod:
        config = DownsampleConfig(method=method, factor=factor)
        downsampled = downsampler.downsample(signal, config)
        metric_values = metrics.compute_all(signal, downsampled)
        results[method.value] = metric_values

    # Print comparison
    print(f"\nMetrics for factor={factor}:")
    print("-" * 80)
    print(f"{'Metric':<30} | ", end="")
    for method in DownsampleMethod:
        print(f"{method.value:<12} | ", end="")
    print()
    print("-" * 80)

    metric_names = list(results[DownsampleMethod.DECIMATE.value].keys())
    for metric in metric_names[:8]:  # Show first 8 metrics
        print(f"{metric:<30} | ", end="")
        for method in DownsampleMethod:
            val = results[method.value][metric]
            if val < 0.01:
                print(f"{val:<12.2e} | ", end="")
            else:
                print(f"{val:<12.4f} | ", end="")
        print()


def example_quick_evaluation():
    """Demonstrate quick evaluation workflow."""
    print("\nExample 3: Quick Evaluation")
    print("=" * 50)

    # Generate synthetic dataset
    np.random.seed(42)
    n_signals = 50
    signal_length = 5000

    signals = []
    labels = []

    # Class 0: Low frequency
    for _ in range(n_signals // 2):
        t = np.linspace(0, 1, signal_length)
        sig = np.sin(2 * np.pi * 3 * t) + 0.2 * np.random.randn(signal_length)
        signals.append(sig.astype(np.float64))
        labels.append(0)

    # Class 1: High frequency
    for _ in range(n_signals - n_signals // 2):
        t = np.linspace(0, 1, signal_length)
        sig = np.sin(2 * np.pi * 15 * t) + 0.3 * np.random.randn(signal_length)
        signals.append(sig.astype(np.float64))
        labels.append(1)

    labels = np.array(labels)

    print(f"Dataset: {len(signals)} signals, {signal_length} samples each")
    print(f"Classes: {np.bincount(labels)}")

    # Run quick evaluation
    print("\nRunning quick evaluation...")
    results = quick_evaluate(
        signals,
        labels,
        factors=[2, 5, 10, 20],
        methods=[DownsampleMethod.LTTB, DownsampleMethod.DECIMATE],
    )

    print("\nResults (accuracy):")
    print("-" * 40)
    for config, acc in sorted(results.items(), key=lambda x: -x[1]):
        print(f"  {config:<25}: {acc:.4f}")


def main():
    """Run all examples."""
    print("SignalSlim Basic Usage Examples")
    print("=" * 60)

    example_downsampling()
    example_metrics()
    example_quick_evaluation()

    print("\n" + "=" * 60)
    print("All examples completed!")


if __name__ == "__main__":
    main()
