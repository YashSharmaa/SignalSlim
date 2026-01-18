"""
Visualization utilities for SignalSlim analysis.

Provides plotting functions for:
- Accuracy vs downsampling factor
- SHAP value analysis
- Feature importance trajectories
- Pareto front (speedup vs accuracy)
- Signal comparison
"""

from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.figure import Figure
import seaborn as sns


def set_style():
    """Set consistent plotting style."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams["figure.figsize"] = (10, 6)
    plt.rcParams["font.size"] = 11
    plt.rcParams["axes.titlesize"] = 13
    plt.rcParams["axes.labelsize"] = 11


def plot_accuracy_vs_factor(
    results: dict[str, dict[int, float]],
    original_accuracy: float | None = None,
    original_std: float | None = None,
    critical_factors: dict[str, int] | None = None,
    title: str = "Classification Accuracy vs Downsampling Factor",
    figsize: tuple[int, int] = (12, 7),
) -> Figure:
    """
    Plot accuracy curves for different downsampling methods.

    Args:
        results: Dict mapping method names to {factor: accuracy} dicts
        original_accuracy: Baseline accuracy (horizontal line)
        original_std: Standard deviation of baseline
        critical_factors: Dict mapping methods to their critical factors
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    set_style()
    fig, ax = plt.subplots(figsize=figsize)

    colors = plt.cm.tab10(np.linspace(0, 1, len(results)))
    markers = ["o", "s", "^", "D", "v"]

    for (method, factor_accs), color, marker in zip(results.items(), colors, markers):
        factors = sorted(factor_accs.keys())
        accs = [factor_accs[f] for f in factors]

        ax.plot(
            factors,
            accs,
            marker=marker,
            color=color,
            label=method,
            linewidth=2,
            markersize=6,
            alpha=0.8,
        )

        # Mark critical factor
        if critical_factors and method in critical_factors:
            cf = critical_factors[method]
            if cf in factor_accs:
                ax.scatter(
                    [cf],
                    [factor_accs[cf]],
                    s=200,
                    marker="*",
                    color=color,
                    edgecolor="black",
                    zorder=5,
                    linewidths=1.5,
                )

    # Baseline
    if original_accuracy is not None:
        ax.axhline(
            y=original_accuracy,
            color="gray",
            linestyle="--",
            linewidth=2,
            label="Original",
        )
        if original_std is not None:
            ax.fill_between(
                ax.get_xlim(),
                original_accuracy - original_std,
                original_accuracy + original_std,
                color="gray",
                alpha=0.2,
            )

    ax.set_xlabel("Downsampling Factor")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.set_xscale("log")

    plt.tight_layout()
    return fig


def plot_shap_values(
    shap_values: dict[str, float],
    metric_similarities: dict[str, str] | None = None,
    title: str = "SHAP Feature Importance",
    figsize: tuple[int, int] = (10, 8),
) -> Figure:
    """
    Plot SHAP values as horizontal bar chart.

    Args:
        shap_values: Dict mapping metric names to SHAP values
        metric_similarities: Dict mapping metrics to 'good' or 'bad' for coloring
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    set_style()
    fig, ax = plt.subplots(figsize=figsize)

    # Sort by absolute value
    sorted_items = sorted(shap_values.items(), key=lambda x: abs(x[1]), reverse=True)
    metrics = [item[0] for item in sorted_items]
    values = [item[1] for item in sorted_items]

    # Color based on similarity interpretation
    if metric_similarities:
        colors = [
            "#2ecc71" if metric_similarities.get(m) == "good" else "#e74c3c"
            for m in metrics
        ]
    else:
        colors = ["#3498db"] * len(metrics)

    y_pos = np.arange(len(metrics))
    ax.barh(y_pos, values, color=colors, alpha=0.8, edgecolor="black", linewidth=0.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(metrics)
    ax.set_xlabel("Mean |SHAP Value|")
    ax.set_title(title)
    ax.invert_yaxis()

    # Legend
    if metric_similarities:
        good_patch = mpatches.Patch(color="#2ecc71", label="Preserving = Better")
        bad_patch = mpatches.Patch(color="#e74c3c", label="Preserving = Worse")
        ax.legend(handles=[good_patch, bad_patch], loc="lower right")

    plt.tight_layout()
    return fig


def plot_pareto_front(
    configs: list[str],
    extraction_times: list[float],
    accuracies: list[float],
    highlight_pareto: bool = True,
    title: str = "Accuracy vs Feature Extraction Time",
    figsize: tuple[int, int] = (12, 8),
) -> Figure:
    """
    Plot Pareto front of extraction time vs accuracy.

    Args:
        configs: Configuration names
        extraction_times: Feature extraction times
        accuracies: Classification accuracies
        highlight_pareto: Whether to highlight Pareto-optimal points
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    set_style()
    fig, ax = plt.subplots(figsize=figsize)

    # Find Pareto-optimal points
    def is_pareto_optimal(time_i, acc_i, times, accs):
        for t, a in zip(times, accs):
            # Dominated if another point has lower time AND higher accuracy
            if t < time_i and a > acc_i:
                return False
        return True

    pareto_mask = [
        is_pareto_optimal(t, a, extraction_times, accuracies)
        for t, a in zip(extraction_times, accuracies)
    ]

    # Plot all points
    ax.scatter(
        extraction_times,
        accuracies,
        c=["#e74c3c" if p else "#3498db" for p in pareto_mask],
        s=[150 if p else 50 for p in pareto_mask],
        alpha=0.7,
        edgecolors="black" if highlight_pareto else "none",
        linewidths=[2 if p else 0 for p in pareto_mask],
        zorder=3,
    )

    # Connect Pareto front
    if highlight_pareto:
        pareto_points = [
            (t, a) for t, a, p in zip(extraction_times, accuracies, pareto_mask) if p
        ]
        pareto_points.sort(key=lambda x: x[0])
        if pareto_points:
            pareto_times, pareto_accs = zip(*pareto_points)
            ax.plot(
                pareto_times,
                pareto_accs,
                "r--",
                linewidth=2,
                alpha=0.7,
                label="Pareto Front",
            )

    # Annotate Pareto points
    for cfg, t, a, is_p in zip(configs, extraction_times, accuracies, pareto_mask):
        if is_p:
            ax.annotate(
                cfg,
                (t, a),
                xytext=(5, 5),
                textcoords="offset points",
                fontsize=8,
                alpha=0.8,
            )

    ax.set_xlabel("Feature Extraction Time (seconds)")
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.set_xscale("log")
    ax.legend()

    plt.tight_layout()
    return fig


def plot_signal_comparison(
    original: NDArray[np.floating],
    downsampled_signals: dict[str, NDArray[np.floating]],
    time_range: tuple[int, int] | None = None,
    title: str = "Signal Comparison",
    figsize: tuple[int, int] = (14, 10),
) -> Figure:
    """
    Plot original signal vs multiple downsampled versions.

    Args:
        original: Original signal array
        downsampled_signals: Dict mapping method names to downsampled arrays
        time_range: Optional (start, end) indices for zooming
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    set_style()
    n_plots = len(downsampled_signals) + 1
    fig, axes = plt.subplots(n_plots, 1, figsize=figsize, sharex=True)

    if time_range:
        start, end = time_range
        original = original[start:end]

    # Original signal
    axes[0].plot(original, color="#2c3e50", linewidth=0.8, label="Original")
    axes[0].set_ylabel("Amplitude")
    axes[0].set_title("Original Signal")
    axes[0].legend(loc="upper right")

    # Downsampled signals
    colors = plt.cm.Set2(np.linspace(0, 1, len(downsampled_signals)))
    for ax, (method, sig), color in zip(axes[1:], downsampled_signals.items(), colors):
        if time_range:
            # Adjust downsampled indices
            ratio = len(sig) / len(original)
            sig_start = int(start * ratio)
            sig_end = int(end * ratio)
            sig = sig[sig_start:sig_end]

        # Interpolate for visual comparison
        x_down = np.linspace(0, len(original) - 1, len(sig))
        ax.plot(x_down, sig, color=color, linewidth=0.8, label=method, alpha=0.8)

        # Show original for reference
        ax.plot(np.arange(len(original)), original, color="#bdc3c7", linewidth=0.3, alpha=0.5)

        ax.set_ylabel("Amplitude")
        ax.set_title(f"{method}")
        ax.legend(loc="upper right")

    axes[-1].set_xlabel("Sample Index")
    fig.suptitle(title, fontsize=14, y=1.02)

    plt.tight_layout()
    return fig


def plot_metric_heatmap(
    metrics_df: pd.DataFrame,
    title: str = "Distance Metrics by Configuration",
    figsize: tuple[int, int] = (14, 10),
) -> Figure:
    """
    Plot heatmap of distance metrics across configurations.

    Args:
        metrics_df: DataFrame with configs as index, metrics as columns
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    set_style()
    fig, ax = plt.subplots(figsize=figsize)

    # Normalize metrics for visualization
    normalized = (metrics_df - metrics_df.min()) / (metrics_df.max() - metrics_df.min() + 1e-10)

    sns.heatmap(
        normalized,
        ax=ax,
        cmap="RdYlGn_r",
        annot=False,
        cbar_kws={"label": "Normalized Distance (0=similar, 1=different)"},
    )

    ax.set_title(title)
    ax.set_xlabel("Metric")
    ax.set_ylabel("Configuration")

    plt.tight_layout()
    return fig


def plot_feature_importance_trajectory(
    importance_vectors: dict[str, list[NDArray]],
    method: str = "mds",
    title: str = "Feature Importance Trajectories",
    figsize: tuple[int, int] = (12, 10),
) -> Figure:
    """
    Plot feature importance evolution in embedded space.

    Args:
        importance_vectors: Dict mapping method names to list of importance vectors
            (one per factor, in increasing order)
        method: Dimensionality reduction method ('mds', 'pca', 'tsne')
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    from sklearn.manifold import MDS, TSNE
    from sklearn.decomposition import PCA

    set_style()

    # Collect all vectors
    all_vectors = []
    labels = []
    for method_name, vectors in importance_vectors.items():
        all_vectors.extend(vectors)
        labels.extend([(method_name, i) for i in range(len(vectors))])

    if not all_vectors:
        fig, ax = plt.subplots(figsize=figsize)
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        return fig

    X = np.vstack(all_vectors)

    # Dimensionality reduction
    if method == "mds":
        reducer = MDS(n_components=3, random_state=42, normalized_stress="auto")
    elif method == "tsne":
        reducer = TSNE(n_components=3, random_state=42, perplexity=min(30, len(X) - 1))
    else:
        reducer = PCA(n_components=3)

    embedded = reducer.fit_transform(X)

    # 3D plot
    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection="3d")

    colors = plt.cm.tab10(np.linspace(0, 1, len(importance_vectors)))

    for method_name, color in zip(importance_vectors.keys(), colors):
        mask = [label[0] == method_name for label in labels]
        points = embedded[mask]

        # Plot trajectory
        ax.plot(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color=color,
            linewidth=2,
            label=method_name,
            alpha=0.8,
        )

        # Plot points
        ax.scatter(
            points[:, 0],
            points[:, 1],
            points[:, 2],
            color=color,
            s=50,
            alpha=0.6,
        )

        # Mark start and end
        if len(points) > 0:
            ax.scatter(
                [points[0, 0]],
                [points[0, 1]],
                [points[0, 2]],
                color=color,
                s=150,
                marker="o",
                edgecolor="black",
                linewidth=2,
            )
            ax.scatter(
                [points[-1, 0]],
                [points[-1, 1]],
                [points[-1, 2]],
                color=color,
                s=150,
                marker="X",
                edgecolor="black",
                linewidth=2,
            )

    ax.set_xlabel("Dim 1")
    ax.set_ylabel("Dim 2")
    ax.set_zlabel("Dim 3")
    ax.set_title(title)
    ax.legend()

    return fig


def plot_per_class_metrics(
    sensitivities: dict[str, dict[Any, float]],
    specificities: dict[str, dict[Any, float]],
    title: str = "Per-Class Performance",
    figsize: tuple[int, int] = (14, 6),
) -> Figure:
    """
    Plot per-class sensitivity and specificity.

    Args:
        sensitivities: Dict mapping config names to {class: sensitivity} dicts
        specificities: Dict mapping config names to {class: specificity} dicts
        title: Plot title
        figsize: Figure size

    Returns:
        Matplotlib Figure
    """
    set_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

    # Get all classes
    classes = list(next(iter(sensitivities.values())).keys())
    configs = list(sensitivities.keys())
    n_classes = len(classes)
    n_configs = len(configs)

    x = np.arange(n_classes)
    width = 0.8 / n_configs

    colors = plt.cm.viridis(np.linspace(0.2, 0.8, n_configs))

    # Sensitivity plot
    for i, (cfg, sens) in enumerate(sensitivities.items()):
        values = [sens.get(c, 0) for c in classes]
        ax1.bar(x + i * width, values, width, label=cfg, color=colors[i], alpha=0.8)

    ax1.set_xlabel("Class")
    ax1.set_ylabel("Sensitivity")
    ax1.set_title("Sensitivity by Class")
    ax1.set_xticks(x + width * (n_configs - 1) / 2)
    ax1.set_xticklabels(classes)
    ax1.legend(loc="best", fontsize=8)
    ax1.set_ylim(0, 1.1)

    # Specificity plot
    for i, (cfg, spec) in enumerate(specificities.items()):
        values = [spec.get(c, 0) for c in classes]
        ax2.bar(x + i * width, values, width, label=cfg, color=colors[i], alpha=0.8)

    ax2.set_xlabel("Class")
    ax2.set_ylabel("Specificity")
    ax2.set_title("Specificity by Class")
    ax2.set_xticks(x + width * (n_configs - 1) / 2)
    ax2.set_xticklabels(classes)
    ax2.legend(loc="best", fontsize=8)
    ax2.set_ylim(0, 1.1)

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()
    return fig


def save_all_figures(figures: dict[str, Figure], output_dir: str, dpi: int = 150) -> None:
    """
    Save all figures to files.

    Args:
        figures: Dict mapping figure names to Figure objects
        output_dir: Output directory path
        dpi: Resolution for saved images
    """
    import os

    os.makedirs(output_dir, exist_ok=True)

    for name, fig in figures.items():
        filepath = os.path.join(output_dir, f"{name}.png")
        fig.savefig(filepath, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
