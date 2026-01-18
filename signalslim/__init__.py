"""
SignalSlim: Find the fastest sampling rate that preserves what your model actually needs.

A workflow for systematically evaluating downsampling effects on high-frequency time series.
"""

__version__ = "0.1.0"

from signalslim.downsampling import Downsampler, DownsampleConfig
from signalslim.metrics import DistanceMetrics
from signalslim.classification import ClassificationPipeline
from signalslim.ranking import RankingModel
from signalslim.workflow import SignalSlimWorkflow

__all__ = [
    "Downsampler",
    "DownsampleConfig",
    "DistanceMetrics",
    "ClassificationPipeline",
    "RankingModel",
    "SignalSlimWorkflow",
]
