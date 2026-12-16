"""Studio FX chains, sidechain routing, and mastering."""

from vibewhl.fx.chain import FXChain
from vibewhl.fx.master import master_bus, measure_true_peak_dbtp
from vibewhl.fx.routing import dynamic_vocal_pocket, parallel_saturate, sidechain_duck

__all__ = [
    "FXChain",
    "dynamic_vocal_pocket",
    "master_bus",
    "measure_true_peak_dbtp",
    "parallel_saturate",
    "sidechain_duck",
]
