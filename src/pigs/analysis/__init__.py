"""Statistical analysis of block results (pure NumPy)."""

from pigs.analysis.statistics import (
    binning_analysis,
    combine_replicas,
    integrated_autocorrelation_time,
    jackknife,
)

__all__ = [
    "binning_analysis",
    "combine_replicas",
    "integrated_autocorrelation_time",
    "jackknife",
]
