from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import DataBundle, compute_usd_returns
from .portfolio import PortfolioParams, apply_vol_target, signal_to_weights


@dataclass(frozen=True)
class BacktestParams:
    commission_bps: float = 1.0
    fx_fee_bps: float = 2.0
    slippage_multiplier: float = 1.0
    borrow_cost_multiplier: float = 1.0
    annualization: int = 252

    def to_dict(self) -> dict:
        return asdict(self)


def estimate_transaction_costs(
    weights: pd.DataFrame,
    spread_bps: pd.DataFrame,
    borrow_bps: pd.DataFrame | None,
    params: BacktestParams,
) -> pd.DataFrame:
    turnover = weights.diff().abs().fillna(weights.abs())
    half_spread = spread_bps.reindex_like(weights).ffill().fillna(0.0) / 2.0 / 10_000.0
    trade_cost = turnover * (
        params.slippage_multiplier * half_spread + (params.commission_bps + params.fx_fee_bps) / 10_000.0
    )
    if borrow_bps is not None:
        borrow = borrow_bps.reindex_like(weights).ffill().fillna(0.0)
        short_cost = weights.clip(upper=0).abs() * (
            params.borrow_cost_multiplier * borrow / 10_000.0 / params.annualization
        )
        trade_cost = trade_cost + short_cost
    return trade_cost


def run_backtest(
    bundle: DataBundle,
    signal: pd.DataFrame,
    portfolio_params: PortfolioParams,
    backtest_params: BacktestParams = BacktestParams(),
) -> dict[str, pd.DataFrame | pd.Series]:
    """Run a realistic-enough daily close-to-close backtest.

    Weights are generated from information at date t and applied to returns from
    t to t+1 via weights.shift(1), reducing accidental look-ahead bias.
    """
    b = bundle.aligned()
    asset_ret = compute_usd_returns(b.prices_local, b.fx_usd_per_local)
    signal = signal.reindex_like(asset_ret).fillna(0.0)
    weights = signal_to_weights(signal, portfolio_params)
    weights = apply_vol_target(
        weights,
        asset_ret,
        portfolio_params.vol_target,
        portfolio_params.vol_lookback,
        portfolio_params.max_leverage,
    )
    costs = estimate_transaction_costs(weights, b.spread_bps, b.borrow_bps, backtest_params)
    gross_pnl = weights.shift(1).fillna(0.0) * asset_ret
    net_pnl = gross_pnl - costs
    returns = net_pnl.sum(axis=1).rename("strategy_return")
    turnover = weights.diff().abs().sum(axis=1).fillna(weights.abs().sum(axis=1)).rename("turnover")
    equity = (1.0 + returns).cumprod().rename("equity")

    return {
        "returns": returns,
        "equity": equity,
        "weights": weights,
        "gross_pnl": gross_pnl,
        "costs": costs,
        "turnover": turnover,
        "asset_returns_usd": asset_ret,
    }


def compute_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    annualization: int = 252,
) -> dict[str, float]:
    """Compute compact backtest diagnostics."""
    r = returns.dropna().astype(float)
    if len(r) == 0:
        return {}
    equity = (1.0 + r).cumprod()
    total_return = equity.iloc[-1] - 1.0
    ann_return = equity.iloc[-1] ** (annualization / max(len(r), 1)) - 1.0
    ann_vol = r.std(ddof=0) * np.sqrt(annualization)
    sharpe = np.nan if ann_vol == 0 else r.mean() / r.std(ddof=0) * np.sqrt(annualization)
    downside = r[r < 0].std(ddof=0) * np.sqrt(annualization)
    sortino = np.nan if downside == 0 else ann_return / downside
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    max_drawdown = drawdown.min()
    calmar = np.nan if max_drawdown == 0 else ann_return / abs(max_drawdown)
    hit_rate = (r > 0).mean()

    out = {
        "n_days": float(len(r)),
        "total_return": float(total_return),
        "ann_return": float(ann_return),
        "ann_vol": float(ann_vol),
        "sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "sortino": float(sortino) if np.isfinite(sortino) else np.nan,
        "max_drawdown": float(max_drawdown),
        "calmar": float(calmar) if np.isfinite(calmar) else np.nan,
        "hit_rate": float(hit_rate),
        "mean_daily_return": float(r.mean()),
        "worst_day": float(r.min()),
        "best_day": float(r.max()),
    }

    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index).fillna(0.0)
        active = r - b
        te = active.std(ddof=0) * np.sqrt(annualization)
        info = np.nan if te == 0 else active.mean() / active.std(ddof=0) * np.sqrt(annualization)
        out.update(
            {
                "benchmark_total_return": float((1.0 + b).cumprod().iloc[-1] - 1.0),
                "active_total_return": float((1.0 + r).prod() - (1.0 + b).prod()),
                "tracking_error": float(te),
                "information_ratio": float(info) if np.isfinite(info) else np.nan,
            }
        )
    return out
