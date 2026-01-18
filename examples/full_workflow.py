"""
Full SignalSlim workflow example.

Demonstrates the complete 5-step workflow with synthetic EMG-like data.
"""

import numpy as np
import matplotlib.pyplot as plt

from signalslim import SignalSlimWorkflow
from signalslim.workflow import WorkflowConfig
from signalslim.downsampling import DownsampleMethod
from signalslim.visualization import (
    plot_accuracy_vs_factor,
    plot_shap_values,
    plot_pareto_front,
    plot_signal_comparison,
)


def generate_emg_like_data(
    n_signals: int = 100,
    signal_length: int = 20000,
    sampling_rate: int = 20000,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Generate synthetic EMG-like signals with three classes.

    Classes represent:
    - 0: Normal/Control patterns
    - 1: Myopathic patterns (small, short MUAPs)
    - 2: Neuropathic patterns (large, long MUAPs)
    """
    np.random.seed(42)

    signals = []
    labels = []

    t = np.arange(signal_length) / sampling_rate

    def generate_muap(width, amplitude):
        """Generate a motor unit action potential waveform."""
        x = np.linspace(-3, 3, int(width * sampling_rate / 1000))
        # Triphasic MUAP shape
        muap = amplitude * (
            -0.3 * np.exp(-((x + 1) ** 2))
            + 1.0 * np.exp(-(x**2) / 0.5)
            - 0.3 * np.exp(-((x - 1) ** 2))
        )
        return muap

    for _ in range(n_signals):
        # Choose class
        class_label = np.random.choice([0, 1, 2], p=[0.4, 0.3, 0.3])

        # Base signal (background noise)
        signal = 0.05 * np.random.randn(signal_length)

        # Add MUAPs based on class
        if class_label == 0:  # Normal
            n_muaps = np.random.randint(30, 50)
            muap_width = np.random.uniform(3, 5)  # ms
            muap_amp = np.random.uniform(0.5, 1.0)
        elif class_label == 1:  # Myopathic (small, short)
            n_muaps = np.random.randint(60, 100)
            muap_width = np.random.uniform(1, 3)
            muap_amp = np.random.uniform(0.2, 0.5)
        else:  # Neuropathic (large, long)
            n_muaps = np.random.randint(15, 30)
            muap_width = np.random.uniform(6, 10)
            muap_amp = np.random.uniform(1.0, 2.0)

        # Add MUAPs at random locations
        muap = generate_muap(muap_width, muap_amp)
        for _ in range(n_muaps):
            loc = np.random.randint(len(muap), signal_length - len(muap))
            # Vary amplitude slightly
            amp_var = np.random.uniform(0.8, 1.2)
            signal[loc : loc + len(muap)] += muap * amp_var

        signals.append(signal.astype(np.float64))
        labels.append(class_label)

    return signals, np.array(labels)


def main():
    """Run full workflow demonstration."""
    print("SignalSlim Full Workflow Example")
    print("=" * 60)

    # Generate data
    print("\nStep 0: Generating synthetic EMG-like data...")
    signals, labels = generate_emg_like_data(n_signals=60, signal_length=10000)

    print(f"  Signals: {len(signals)}")
    print(f"  Signal length: {len(signals[0])}")
    print(f"  Classes: {np.bincount(labels)} (Normal, Myopathic, Neuropathic)")

    # Configure workflow
    config = WorkflowConfig(
        factors=[2, 5, 10, 20, 30, 50],
        methods=[
            DownsampleMethod.DECIMATE,
            DownsampleMethod.MINMAX,
            DownsampleMethod.LTTB,
        ],
        n_folds=5,
        n_estimators=100,
        boruta_max_iter=20,
        output_dir="./workflow_output",
        n_jobs=-1,
    )

    # Run workflow
    print("\nRunning SignalSlim workflow...")
    print("  This will:")
    print("  1. Downsample signals with all configurations")
    print("  2. Compute distance metrics")
    print("  3. Run classification pipeline")
    print("  4. Train ranking model with SHAP analysis")
    print("  5. Analyze and save results")
    print()

    workflow = SignalSlimWorkflow(config)
    results = workflow.run(signals, labels, verbose=True)

    # Print summary
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    print(f"\nBest configuration: {results.best_config}")

    print("\nTop 5 configurations by accuracy:")
    sorted_configs = sorted(
        results.classification_results.items(),
        key=lambda x: x[1].accuracy,
        reverse=True,
    )[:5]
    for cfg, res in sorted_configs:
        print(f"  {cfg:<25}: {res.accuracy:.4f} (+/- {res.accuracy_std:.4f})")

    print(f"\nPareto-optimal configurations: {results.pareto_configs}")

    print("\nCritical factors (where accuracy significantly drops):")
    for method, factor in results.critical_factors.items():
        print(f"  {method}: factor {factor}")

    print("\nSpeedup summary (feature extraction time vs original):")
    speedups = sorted(results.speedup_summary.items(), key=lambda x: -x[1])[:5]
    for cfg, speedup in speedups:
        if cfg != "original":
            acc = results.classification_results.get(cfg)
            if acc:
                print(f"  {cfg:<25}: {speedup:.1f}x faster (acc: {acc.accuracy:.4f})")

    if results.ranking_result:
        print(f"\nRanking model Kendall's tau: {results.ranking_result.kendall_tau:.3f}")

        print("\nTop SHAP values (most important metrics for ranking):")
        sorted_shap = sorted(
            results.ranking_result.shap_values.items(), key=lambda x: -abs(x[1])
        )[:5]
        for metric, value in sorted_shap:
            print(f"  {metric:<25}: {value:.4f}")

    # Generate visualizations
    print("\nGenerating visualizations...")

    # Accuracy vs factor
    accuracy_by_method = {}
    for cfg, res in results.classification_results.items():
        if "_f" in cfg:
            method, factor = cfg.rsplit("_f", 1)
            factor = int(factor)
            if method not in accuracy_by_method:
                accuracy_by_method[method] = {}
            accuracy_by_method[method][factor] = res.accuracy

    if accuracy_by_method:
        orig_acc = results.classification_results.get("original")
        fig = plot_accuracy_vs_factor(
            accuracy_by_method,
            original_accuracy=orig_acc.accuracy if orig_acc else None,
            original_std=orig_acc.accuracy_std if orig_acc else None,
            critical_factors=results.critical_factors,
        )
        fig.savefig("workflow_output/accuracy_vs_factor.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: accuracy_vs_factor.png")

    # SHAP values
    if results.ranking_result:
        fig = plot_shap_values(results.ranking_result.shap_values)
        fig.savefig("workflow_output/shap_values.png", dpi=150, bbox_inches="tight")
        plt.close(fig)
        print("  Saved: shap_values.png")

    # Pareto front
    configs = list(results.classification_results.keys())
    times = [results.extraction_times.get(c, 0) for c in configs]
    accs = [results.classification_results[c].accuracy for c in configs]

    fig = plot_pareto_front(configs, times, accs)
    fig.savefig("workflow_output/pareto_front.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("  Saved: pareto_front.png")

    print("\n" + "=" * 60)
    print("Workflow complete! Results saved to ./workflow_output/")


if __name__ == "__main__":
    main()
