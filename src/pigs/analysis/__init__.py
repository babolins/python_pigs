"""Statistical analysis of block results (pure NumPy)."""

from pigs.analysis.spectrum import feynman_spectrum
from pigs.analysis.statistics import (
    binning_analysis,
    combine_replicas,
    integrated_autocorrelation_time,
    jackknife,
)

__all__ = [
    "binning_analysis",
    "combine_replicas",
    "feynman_spectrum",
    "integrated_autocorrelation_time",
    "jackknife",
]
