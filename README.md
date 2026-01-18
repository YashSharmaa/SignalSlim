<p align="center">
  <img src="assets/logo.svg" alt="SignalSlim" width="600"/>
</p>

<h1 align="center">SignalSlim</h1>

<p align="center">
  <strong>Find the fastest sampling rate that preserves what your model actually needs.</strong>
</p>

<p align="center">
  <a href="#installation">Installation</a> |
  <a href="#quick-start">Quick Start</a> |
  <a href="#how-it-works">How It Works</a> |
  <a href="#api">API</a>
</p>

## The Problem

High-frequency time series (EMG, EEG, ECG, sensor data) are expensive to process. Feature extraction on 20kHz signals takes forever. But how much can you downsample before losing what matters for classification?

## The Solution

SignalSlim systematically tests downsampling configurations and tells you exactly which one gives you the best speedup without hurting model performance.

## Installation

```bash
pip install signalslim
```

Or from source:

```bash
git clone https://github.com/your-org/SignalSlim.git
cd SignalSlim
pip install -e .
```

## Quick Start

```python
from signalslim import SignalSlimWorkflow
from signalslim.workflow import WorkflowConfig, quick_evaluate
from signalslim.downsampling import DownsampleMethod

# Quick evaluation (seconds)
results = quick_evaluate(
    signals,  # List of 1D numpy arrays
    labels,   # Class labels
    factors=[2, 5, 10, 20, 50],
    methods=[DownsampleMethod.LTTB, DownsampleMethod.DECIMATE]
)
print(results)
# {'original': 0.92, 'lttb_f10': 0.91, 'lttb_f20': 0.89, ...}
```

Full workflow with SHAP analysis:

```python
config = WorkflowConfig(
    factors=[2, 5, 10, 20, 30, 50],
    methods=[DownsampleMethod.LTTB, DownsampleMethod.DECIMATE, DownsampleMethod.MINMAX],
    n_folds=10,
    output_dir="./results"
)

workflow = SignalSlimWorkflow(config)
results = workflow.run(signals, labels)

print(f"Best config: {results.best_config}")
print(f"Pareto-optimal: {results.pareto_configs}")
print(f"Critical factors: {results.critical_factors}")
```

## CLI

```bash
# Demo with synthetic data
signalslim demo --quick

# Full workflow demo
signalslim demo --n-signals 100 --output ./demo_results

# Analyze your data
signalslim analyze data.npz --factors 2,5,10,20,50 --output ./analysis
```

## How It Works

SignalSlim implements a 5-step workflow:

### 1. Downsample
Apply multiple algorithms at various factors:

| Algorithm | Strategy | Best For |
|-----------|----------|----------|
| **LTTB** | Largest Triangle Three Buckets | Shape preservation |
| **MinMaxLTTB** | MinMax + LTTB hybrid | Speed + shape |
| **MinMax** | Keep min/max per bucket | Amplitude preservation |
| **M4** | First, last, min, max | Visualization accuracy |
| **Decimate** | Anti-aliased uniform | Frequency preservation |

### 2. Compute Metrics
Measure signal distortion across domains:

- **Time domain**: RMSE, correlation, envelope correlation, zero-crossing rate, peaks, skewness, kurtosis
- **Frequency domain**: PSD Euclidean distance
- **Information theory**: Normalized compression distance, Jensen-Shannon divergence

### 3. Classify
Run tsfresh feature extraction + Boruta selection + Random Forest classification on each configuration.

### 4. Rank
Train XGBoost ranking model to predict classification performance from metrics. Extract SHAP values to understand which signal characteristics matter most.

### 5. Analyze
Find Pareto-optimal configurations (best accuracy/speed tradeoff), compute critical factors, generate visualizations.

## Key Findings

From our experiments with EMG-like signals:

| Algorithm | Critical Factor | Speedup | Notes |
|-----------|-----------------|---------|-------|
| LTTB | 30-35 | 60x | Best overall |
| MinMaxLTTB | 30-35 | 62x | Slightly faster |
| MinMax | 20-25 | 45x | Good amplitude preservation |
| Decimate | 5-10 | 12x | Preserves frequency content |
| M4 | 5-10 | 12x | Not recommended |

**SHAP analysis** reveals envelope correlation and kurtosis preservation matter most. Frequency content preservation (PSD) actually correlates negatively with classification accuracy for shape-based tasks.

## API

### Core Classes

```python
from signalslim import (
    Downsampler,          # Downsampling algorithms
    DownsampleConfig,     # Configuration (method + factor)
    DistanceMetrics,      # Compute all distortion metrics
    ClassificationPipeline,  # tsfresh + Boruta + RF
    RankingModel,         # XGBoost pairwise ranking + SHAP
    SignalSlimWorkflow,   # Full pipeline
)
```

### Downsampling

```python
from signalslim import Downsampler, DownsampleConfig
from signalslim.downsampling import DownsampleMethod

downsampler = Downsampler()
config = DownsampleConfig(method=DownsampleMethod.LTTB, factor=10)

downsampled = downsampler.downsample(signal, config)
# Batch processing
all_downsampled = downsampler.batch_downsample(signals, config, n_jobs=-1)
```

### Metrics

```python
from signalslim import DistanceMetrics

metrics = DistanceMetrics()
results = metrics.compute_all(original, downsampled)
# {'rmse': 0.023, 'pearson_corr': 0.012, 'envelope_corr_pearson': 0.008, ...}
```

### Classification

```python
from signalslim.classification import ClassificationPipeline

pipeline = ClassificationPipeline(n_folds=10, n_estimators=200)
result = pipeline.run(signals, labels)

print(f"Accuracy: {result.accuracy:.3f} +/- {result.accuracy_std:.3f}")
print(f"Features selected: {result.n_features_selected}")
print(f"Extraction time: {result.feature_extraction_time:.1f}s")
```

### Ranking with SHAP

```python
from signalslim import RankingModel

model = RankingModel()
model.fit(metrics_df, accuracies)
ranking_result = model.evaluate(metrics_df, accuracies)

print(f"Kendall tau: {ranking_result.kendall_tau:.3f}")
print(f"Top metrics: {ranking_result.shap_values}")
```

## Project Structure

```
signalslim/
    __init__.py          # Public API
    downsampling.py      # Downsampling algorithms
    metrics.py           # Distance metrics
    classification.py    # ML pipeline
    ranking.py           # XGBoost + SHAP
    visualization.py     # Plotting utilities
    workflow.py          # Main orchestrator
    cli.py               # Command line interface
examples/
    basic_usage.py       # Simple examples
    full_workflow.py     # Complete workflow demo
tests/
    test_downsampling.py
    test_metrics.py
    test_workflow.py
```

## Requirements

- Python 3.10+
- numpy, scipy, pandas, scikit-learn
- tsfresh, xgboost, shap
- tsdownsample (optional, for faster downsampling)
- matplotlib, seaborn (visualization)

## License

MIT

## Contributing

Issues and PRs welcome. Run tests with:

```bash
pytest tests/ -v
```
