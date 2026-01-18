"""
Command-line interface for SignalSlim.
"""

import argparse
import sys
from pathlib import Path

import numpy as np


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        prog="signalslim",
        description="Find the fastest sampling rate that preserves what your model needs",
    )

    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Demo command
    demo_parser = subparsers.add_parser("demo", help="Run demonstration with synthetic data")
    demo_parser.add_argument(
        "--n-signals", type=int, default=100, help="Number of signals to generate"
    )
    demo_parser.add_argument(
        "--signal-length", type=int, default=10000, help="Length of each signal"
    )
    demo_parser.add_argument(
        "--output", "-o", type=str, default="./demo_output", help="Output directory"
    )
    demo_parser.add_argument(
        "--quick", action="store_true", help="Run quick evaluation only"
    )

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze signal data from file")
    analyze_parser.add_argument("data_file", type=str, help="Path to NumPy data file (.npz)")
    analyze_parser.add_argument(
        "--output", "-o", type=str, default="./analysis_output", help="Output directory"
    )
    analyze_parser.add_argument(
        "--factors",
        type=str,
        default="2,5,10,20,50,100",
        help="Comma-separated downsampling factors",
    )

    args = parser.parse_args()

    if args.command == "demo":
        run_demo(args)
    elif args.command == "analyze":
        run_analyze(args)
    else:
        parser.print_help()


def run_demo(args):
    """Run demonstration with synthetic data."""
    print("SignalSlim Demo")
    print("=" * 50)

    from signalslim.workflow import SignalSlimWorkflow, WorkflowConfig, quick_evaluate
    from signalslim.downsampling import DownsampleMethod

    # Generate synthetic data
    print(f"\nGenerating {args.n_signals} synthetic signals...")
    signals, labels = generate_synthetic_data(args.n_signals, args.signal_length)

    print(f"Signal length: {args.signal_length}")
    print(f"Classes: {np.unique(labels)}")

    if args.quick:
        print("\nRunning quick evaluation...")
        results = quick_evaluate(signals, labels)

        print("\nResults:")
        print("-" * 40)
        for config, acc in sorted(results.items(), key=lambda x: -x[1]):
            print(f"  {config:30s} : {acc:.4f}")
    else:
        print("\nRunning full workflow...")
        config = WorkflowConfig(
            factors=[2, 5, 10, 20, 50],
            methods=[DownsampleMethod.LTTB, DownsampleMethod.DECIMATE, DownsampleMethod.MINMAX],
            output_dir=args.output,
            n_folds=5,
            boruta_max_iter=20,
        )

        workflow = SignalSlimWorkflow(config)
        results = workflow.run(signals, labels, run_ranking=True)

        print("\nResults Summary:")
        print("-" * 40)
        print(f"Best configuration: {results.best_config}")
        print(f"Pareto-optimal configs: {results.pareto_configs}")
        print(f"\nCritical factors: {results.critical_factors}")

        if results.ranking_result:
            print(f"\nRanking model Kendall's tau: {results.ranking_result.kendall_tau:.3f}")
            print("\nTop SHAP values:")
            for metric, value in sorted(
                results.ranking_result.shap_values.items(), key=lambda x: -x[1]
            )[:5]:
                print(f"  {metric}: {value:.4f}")

        print(f"\nResults saved to: {args.output}")


def run_analyze(args):
    """Analyze signal data from file."""
    print("SignalSlim Analysis")
    print("=" * 50)

    from signalslim.workflow import SignalSlimWorkflow, WorkflowConfig

    # Load data
    print(f"\nLoading data from {args.data_file}...")
    data = np.load(args.data_file)

    if "signals" in data and "labels" in data:
        signals = [data["signals"][i] for i in range(len(data["signals"]))]
        labels = data["labels"]
    else:
        print("Error: Data file must contain 'signals' and 'labels' arrays")
        sys.exit(1)

    print(f"Loaded {len(signals)} signals")
    print(f"Signal length: {len(signals[0])}")

    # Parse factors
    factors = [int(f) for f in args.factors.split(",")]

    config = WorkflowConfig(
        factors=factors,
        output_dir=args.output,
    )

    workflow = SignalSlimWorkflow(config)
    results = workflow.run(signals, labels)

    print(f"\nResults saved to: {args.output}")


def generate_synthetic_data(n_signals: int, signal_length: int) -> tuple[list, np.ndarray]:
    """
    Generate synthetic signals for demonstration.

    Creates three classes with distinct characteristics:
    - Class 0: Low frequency, smooth signals
    - Class 1: High frequency, spiky signals
    - Class 2: Mixed frequency with bursts
    """
    np.random.seed(42)

    signals = []
    labels = []

    n_per_class = n_signals // 3

    t = np.linspace(0, 10, signal_length)

    # Class 0: Low frequency smooth
    for _ in range(n_per_class):
        freq = np.random.uniform(1, 3)
        sig = np.sin(2 * np.pi * freq * t) + 0.2 * np.random.randn(signal_length)
        signals.append(sig.astype(np.float64))
        labels.append(0)

    # Class 1: High frequency spiky
    for _ in range(n_per_class):
        freq = np.random.uniform(10, 20)
        sig = np.sin(2 * np.pi * freq * t) + 0.5 * np.random.randn(signal_length)
        # Add spikes
        spike_locs = np.random.randint(0, signal_length, size=20)
        sig[spike_locs] += np.random.uniform(2, 4, size=20) * np.random.choice([-1, 1], size=20)
        signals.append(sig.astype(np.float64))
        labels.append(1)

    # Class 2: Mixed with bursts
    for _ in range(n_signals - 2 * n_per_class):
        freq = np.random.uniform(5, 10)
        sig = 0.5 * np.sin(2 * np.pi * freq * t)
        # Add burst regions
        burst_start = np.random.randint(0, signal_length - 1000)
        burst_freq = np.random.uniform(15, 25)
        burst_t = np.arange(1000) / signal_length * 10
        sig[burst_start : burst_start + 1000] += np.sin(2 * np.pi * burst_freq * burst_t)
        sig += 0.3 * np.random.randn(signal_length)
        signals.append(sig.astype(np.float64))
        labels.append(2)

    return signals, np.array(labels)


if __name__ == "__main__":
    main()
