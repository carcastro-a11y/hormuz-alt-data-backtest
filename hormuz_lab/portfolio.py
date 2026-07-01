from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class PortfolioParams:
    """Knobs for converting signals/forecasts into tradable weights."""

    mode: str = "rank"  # rank, softmax, threshold
    long_frac: float = 0.30
    short_frac: float = 0.30
    gross: float = 1.20
    max_abs_weight: float = 0.25
    softmax_temperature: float = 1.0
    threshold_z: float = 0.25
    dollar_neutral: bool = True
    beta_neutral: bool = False
    vol_target: float | None = None  # annualized target, e.g. 0.12
    vol_lookback: int = 20
    max_leverage: float = 2.0
    rebalance_every: int = 1

    def to_dict(self) -> dict:
        return asdict(self)


def _clip_and_rescale(weights: pd.Series, gross: float, max_abs_weight: float) -> pd.Series:
    w = weights.clip(-max_abs_weight, max_abs_weight)
    current_gross = w.abs().sum()
    if current_gross > 1e-12:
        w = w * (gross / current_gross)
        # A second clip prevents pathological concentration after rescale.
        w = w.clip(-max_abs_weight, max_abs_weight)
    return w


def _enforce_dollar_neutral(weights: pd.Series) -> pd.Series:
    longs = weights.clip(lower=0)
    shorts = weights.clip(upper=0)
    long_sum = longs.sum()
    short_sum = shorts.abs().sum()
    if long_sum > 0 and short_sum > 0:
        side = min(long_sum, short_sum)
        return longs / long_sum * side + shorts / short_sum * side
    return weights - weights.mean()


def _rank_weights(row: pd.Series, params: PortfolioParams) -> pd.Series:
    w = pd.Series(0.0, index=row.index)
    valid = row.dropna()
    n = len(valid)
    if n < 2:
        return w
    n_long = max(1, int(np.floor(n * params.long_frac)))
    n_short = max(1, int(np.floor(n * params.short_frac)))
    if n < n_long + n_short:
        return w
    # High stress = short; low stress = long.
    longs = valid.nsmallest(n_long).index
    shorts = valid.nlargest(n_short).index
    w.loc[longs] = params.gross / 2.0 / n_long
    w.loc[shorts] = -params.gross / 2.0 / n_short
    return w


def _softmax_weights(row: pd.Series, params: PortfolioParams) -> pd.Series:
    valid = row.dropna()
    w = pd.Series(0.0, index=row.index)
    if len(valid) < 2:
        return w
    temp = max(params.softmax_temperature, 1e-6)
    x = (valid - valid.mean()) / (valid.std(ddof=0) + 1e-9)
    # High stress = short. Low stress = long.
    long_score = np.exp((-x / temp).clip(-20, 20))
    short_score = np.exp((x / temp).clip(-20, 20))
    long_w = long_score / long_score.sum() * params.gross / 2.0
    short_w = -short_score / short_score.sum() * params.gross / 2.0
    w.loc[valid.index] = long_w + short_w
    return w


def _threshold_weights(row: pd.Series, params: PortfolioParams) -> pd.Series:
    valid = row.dropna()
    w = pd.Series(0.0, index=row.index)
    if len(valid) < 2:
        return w
    z = (valid - valid.mean()) / (valid.std(ddof=0) + 1e-9)
    longs = z[z < -params.threshold_z]
    shorts = z[z > params.threshold_z]
    if len(longs) > 0:
        w.loc[longs.index] = params.gross / 2.0 / len(longs)
    if len(shorts) > 0:
        w.loc[shorts.index] = -params.gross / 2.0 / len(shorts)
    return w


def signal_to_weights(signal: pd.DataFrame, params: PortfolioParams) -> pd.DataFrame:
    """Convert a date x asset signal into portfolio target weights."""
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    for dt, row in signal.iterrows():
        if params.mode == "rank":
            w = _rank_weights(row, params)
        elif params.mode == "softmax":
            w = _softmax_weights(row, params)
        elif params.mode == "threshold":
            w = _threshold_weights(row, params)
        else:
            raise ValueError(f"Unknown portfolio mode: {params.mode}")
        if params.dollar_neutral:
            w = _enforce_dollar_neutral(w)
        w = _clip_and_rescale(w, params.gross, params.max_abs_weight)
        weights.loc[dt] = w

    if params.rebalance_every > 1:
        mask = np.arange(len(weights)) % params.rebalance_every == 0
        weights.loc[~mask, :] = np.nan
        weights = weights.ffill().fillna(0.0)

    return weights


def apply_vol_target(
    weights: pd.DataFrame,
    asset_returns: pd.DataFrame,
    target_vol: float | None,
    lookback: int,
    max_leverage: float,
) -> pd.DataFrame:
    """Scale weights using trailing realized vol of the unscaled portfolio."""
    if target_vol is None:
        return weights
    raw_ret = (weights.shift(1).fillna(0.0) * asset_returns).sum(axis=1)
    realized = raw_ret.rolling(lookback, min_periods=max(5, lookback // 2)).std(ddof=0) * np.sqrt(252)
    scaler = (target_vol / realized.replace(0, np.nan)).clip(upper=max_leverage).fillna(1.0)
    return weights.mul(scaler, axis=0)
