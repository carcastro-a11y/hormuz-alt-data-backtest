from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .backtest import BacktestParams, compute_metrics, run_backtest
from .data import DataBundle
from .features import FeatureParams, build_feature_panels, combine_handcrafted_signal
from .models import MLParams, predict_panel_returns
from .portfolio import PortfolioParams


@dataclass(frozen=True)
class ExperimentConfig:
    signal_mode: str = "handcrafted"  # handcrafted, ml_ridge, ml_elasticnet, ml_gbrt, ml_rf
    feature_params: FeatureParams = FeatureParams()
    portfolio_params: PortfolioParams = PortfolioParams()
    backtest_params: BacktestParams = BacktestParams()
    ml_params: MLParams = MLParams()
    objective: str = "robust_score"  # robust_score, sharpe, total_return, calmar
    train_end: str | None = None
    test_start: str | None = None

    def to_flat_dict(self) -> dict[str, Any]:
        out = {"signal_mode": self.signal_mode, "objective": self.objective}
        out.update({f"feature__{k}": v for k, v in self.feature_params.to_dict().items()})
        out.update({f"portfolio__{k}": v for k, v in self.portfolio_params.to_dict().items()})
        out.update({f"backtest__{k}": v for k, v in self.backtest_params.to_dict().items()})
        out.update({f"ml__{k}": v for k, v in asdict(self.ml_params).items()})
        return out


def build_signal(bundle: DataBundle, config: ExperimentConfig) -> pd.DataFrame:
    panels = build_feature_panels(bundle, config.feature_params)
    mode = config.signal_mode.lower()
    if mode == "handcrafted":
        return combine_handcrafted_signal(bundle, panels, config.feature_params)
    if mode.startswith("ml_"):
        model_name = mode.replace("ml_", "")
        ml_params = replace(config.ml_params, model_name=model_name)
        return predict_panel_returns(bundle, panels, ml_params)
    raise ValueError(f"Unknown signal_mode: {config.signal_mode}")


def evaluate_config(bundle: DataBundle, config: ExperimentConfig) -> dict[str, Any]:
    signal = build_signal(bundle, config)
    result = run_backtest(bundle, signal, config.portfolio_params, config.backtest_params)
    benchmark_ret = None
    if bundle.benchmark is not None:
        benchmark_ret = bundle.benchmark.pct_change().fillna(0.0)
    metrics = compute_metrics(result["returns"], benchmark_ret, config.backtest_params.annualization)
    metrics["mean_turnover"] = float(result["turnover"].mean())
    metrics["total_cost"] = float(result["costs"].sum(axis=1).sum())
    metrics["robust_score"] = robust_objective(metrics)
    return metrics


def robust_objective(metrics: dict[str, float]) -> float:
    """A deliberately conservative objective for tiny/noisy samples.

    It rewards return quality but penalizes drawdown, turnover, and cost goblins.
    """
    sharpe = metrics.get("sharpe", np.nan)
    calmar = metrics.get("calmar", np.nan)
    total = metrics.get("total_return", 0.0)
    dd = abs(metrics.get("max_drawdown", 0.0))
    turnover = metrics.get("mean_turnover", 0.0)
    cost = metrics.get("total_cost", 0.0)
    sharpe = 0.0 if not np.isfinite(sharpe) else sharpe
    calmar = 0.0 if not np.isfinite(calmar) else calmar
    return float(0.45 * sharpe + 0.25 * calmar + 8.0 * total - 4.0 * dd - 0.15 * turnover - 8.0 * cost)


def walk_forward_splits(
    dates: pd.DatetimeIndex,
    train_days: int = 45,
    test_days: int = 10,
    step_days: int = 10,
) -> list[tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """Return rolling train/test date windows."""
    dates = pd.DatetimeIndex(dates).sort_values().unique()
    splits = []
    i = 0
    while i + train_days + test_days <= len(dates):
        train_start = dates[i]
        train_end = dates[i + train_days - 1]
        test_start = dates[i + train_days]
        test_end = dates[i + train_days + test_days - 1]
        splits.append((train_start, train_end, test_start, test_end))
        i += step_days
    return splits


def _slice_daily_bundle(bundle: DataBundle, start: pd.Timestamp, end: pd.Timestamp) -> DataBundle:
    from .data import DataBundle

    b = bundle.aligned()
    sl = slice(start, end)
    borrow = b.borrow_bps.loc[sl] if b.borrow_bps is not None else None
    bench = b.benchmark.loc[sl] if b.benchmark is not None else None
    return DataBundle(
        prices_local=b.prices_local.loc[sl],
        fx_usd_per_local=b.fx_usd_per_local.loc[sl],
        cpi_yoy=b.cpi_yoy.loc[:end],
        meta=b.meta.copy(),
        brent=b.brent.loc[sl],
        wti=b.wti.loc[sl],
        congestion=b.congestion.loc[sl],
        spread_bps=b.spread_bps.loc[sl],
        borrow_bps=borrow,
        benchmark=bench,
    )


def evaluate_walk_forward(bundle: DataBundle, config: ExperimentConfig, train_days: int = 45, test_days: int = 10) -> dict[str, float]:
    """Evaluate a config across rolling out-of-sample windows.

    Signals are built on the full timeline, but ML signals use internal
    expanding-window training and handcrafted signals are deterministic. We then
    score only the rolling test slices. This avoids starving ML models by giving
    them only a tiny isolated test window.
    """
    try:
        full_signal = build_signal(bundle, config)
        full_result = run_backtest(bundle, full_signal, config.portfolio_params, config.backtest_params)
    except Exception:
        return {"walk_forward_score": np.nan}

    rets = []
    for train_start, train_end, test_start, test_end in walk_forward_splits(bundle.prices_local.index, train_days, test_days):
        # train_start/train_end define the rolling evaluation protocol; config is
        # already fixed before scoring each test window.
        test_returns = full_result["returns"].loc[test_start:test_end]
        if len(test_returns):
            rets.append(test_returns)
    if not rets:
        return {"walk_forward_score": np.nan}
    returns = pd.concat(rets).sort_index()
    metrics = compute_metrics(returns, annualization=config.backtest_params.annualization)
    metrics["robust_score"] = robust_objective(metrics)
    return {f"wf_{k}": v for k, v in metrics.items()}


def _draw_param(rng: np.random.Generator, spec: Any):
    if isinstance(spec, list):
        return spec[int(rng.integers(0, len(spec)))]
    if isinstance(spec, tuple) and len(spec) == 2:
        lo, hi = spec
        if isinstance(lo, int) and isinstance(hi, int):
            return int(rng.integers(lo, hi + 1))
        return float(rng.uniform(float(lo), float(hi)))
    return spec


def sample_config(base: ExperimentConfig, search_space: dict[str, Any], rng: np.random.Generator) -> ExperimentConfig:
    fp = base.feature_params
    pp = base.portfolio_params
    bp = base.backtest_params
    ml = base.ml_params
    signal_mode = base.signal_mode
    objective = base.objective
    for key, spec in search_space.items():
        value = _draw_param(rng, spec)
        if key == "signal_mode":
            signal_mode = value
        elif key.startswith("feature__"):
            fp = replace(fp, **{key.replace("feature__", ""): value})
        elif key.startswith("portfolio__"):
            pp = replace(pp, **{key.replace("portfolio__", ""): value})
        elif key.startswith("backtest__"):
            bp = replace(bp, **{key.replace("backtest__", ""): value})
        elif key.startswith("ml__"):
            ml = replace(ml, **{key.replace("ml__", ""): value})
        elif key == "objective":
            objective = value
        else:
            raise ValueError(f"Unknown search-space key: {key}")
    return ExperimentConfig(signal_mode, fp, pp, bp, ml, objective, base.train_end, base.test_start)


def default_search_space() -> dict[str, Any]:
    """Good first-pass search space: broad enough to explore, small enough for class laptops."""
    return {
        "signal_mode": ["handcrafted", "ml_ridge", "ml_elasticnet", "ml_gbrt"],
        "feature__z_window": [10, 15, 20, 30],
        "feature__congestion_window": [5, 10, 15],
        "feature__fx_momentum_window": [3, 5, 10],
        "feature__brent_momentum_window": [3, 5, 10],
        "feature__depletion_scale_days": (10.0, 45.0),
        "feature__transit_shift_days": (-4.0, 6.0),
        "feature__buffer_multiplier": (0.5, 1.5),
        "feature__reserve_haircut": (0.4, 1.0),
        "feature__normalize_mode": ["both", "time", "cross_section"],
        "feature__w_landed": (0.0, 2.0),
        "feature__w_depletion": (0.0, 2.0),
        "feature__w_congestion": (0.0, 2.0),
        "feature__w_brent_wti": (0.0, 1.5),
        "feature__w_fx_pressure": (0.0, 1.5),
        "feature__w_incident": (0.0, 1.5),
        "feature__w_sentiment_relief": (0.0, 1.5),
        "portfolio__mode": ["rank", "softmax", "threshold"],
        "portfolio__long_frac": [0.20, 0.30, 0.40],
        "portfolio__short_frac": [0.20, 0.30, 0.40],
        "portfolio__gross": (0.6, 1.8),
        "portfolio__max_abs_weight": [0.15, 0.20, 0.25, 0.35],
        "portfolio__softmax_temperature": (0.4, 2.5),
        "portfolio__threshold_z": (0.1, 1.0),
        "portfolio__rebalance_every": [1, 2, 3, 5],
        "portfolio__vol_target": [None, 0.10, 0.15, 0.20],
        "backtest__slippage_multiplier": (0.8, 2.0),
        "backtest__borrow_cost_multiplier": (0.5, 2.0),
        "ml__horizon_days": [3, 5, 10],
        "ml__alpha": (0.01, 10.0),
        "ml__max_depth": [1, 2, 3],
        "ml__n_estimators": [50, 100, 150],
    }


def run_parameter_search(
    bundle: DataBundle,
    base_config: ExperimentConfig | None = None,
    search_space: dict[str, Any] | None = None,
    n_iter: int = 100,
    random_state: int = 42,
    walk_forward: bool = True,
    train_days: int = 45,
    test_days: int = 10,
    verbose: bool = True,
) -> pd.DataFrame:
    """Random-search multiple signal and portfolio architectures.

    Returns a DataFrame sorted by the selected objective. This is intentionally
    simple and transparent. For a serious paper, freeze the search space before
    evaluating a true out-of-sample window.
    """
    base = base_config or ExperimentConfig()
    space = search_space or default_search_space()
    rng = np.random.default_rng(random_state)
    rows = []

    for i in range(n_iter):
        config = sample_config(base, space, rng)
        try:
            metrics = evaluate_config(bundle, config)
            if walk_forward:
                wf = evaluate_walk_forward(bundle, config, train_days=train_days, test_days=test_days)
                metrics.update(wf)
                # Prefer walk-forward score when available. Full-sample score remains diagnostic.
                if np.isfinite(metrics.get("wf_robust_score", np.nan)):
                    metrics["selection_score"] = metrics["wf_robust_score"]
                else:
                    metrics["selection_score"] = metrics.get(config.objective, metrics.get("robust_score", np.nan))
            else:
                metrics["selection_score"] = metrics.get(config.objective, metrics.get("robust_score", np.nan))
            rows.append({**config.to_flat_dict(), **metrics})
        except Exception as exc:
            rows.append({**config.to_flat_dict(), "error": repr(exc), "selection_score": -np.inf})
        if verbose and (i + 1) % max(1, n_iter // 10) == 0:
            print(f"Completed {i + 1}/{n_iter} configurations")

    df = pd.DataFrame(rows)
    return df.sort_values("selection_score", ascending=False).reset_index(drop=True)
