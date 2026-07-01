"""Hormuz strategy experiment lab.

A deliberately small, inspectable research scaffold for testing multi-signal
country/sector trading strategies around a maritime chokepoint shock.
"""

from .data import DataBundle, load_bundle_from_csv_dir, validate_bundle
from .synthetic import make_synthetic_hormuz_data
from .features import FeatureParams, build_feature_panels, combine_handcrafted_signal
from .portfolio import PortfolioParams, signal_to_weights
from .backtest import BacktestParams, run_backtest, compute_metrics
from .optimize import ExperimentConfig, run_parameter_search, walk_forward_splits

__all__ = [
    "DataBundle",
    "load_bundle_from_csv_dir",
    "validate_bundle",
    "make_synthetic_hormuz_data",
    "FeatureParams",
    "build_feature_panels",
    "combine_handcrafted_signal",
    "PortfolioParams",
    "signal_to_weights",
    "BacktestParams",
    "run_backtest",
    "compute_metrics",
    "ExperimentConfig",
    "run_parameter_search",
    "walk_forward_splits",
]
