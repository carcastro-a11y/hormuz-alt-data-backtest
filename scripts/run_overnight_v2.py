from __future__ import annotations

"""
Overnight Hormuz Strategy Lab v2
================================

Lessons baked in from config 21:
- Rebalance grid is 1-10 days by default, plus confidence/event-driven refresh.
- Weights are truly dollar-neutral after caps, not accidentally net-long.
- Low-confidence/no-signal periods go to cash.
- Supports larger stock universes with per-country oil-exposed and non-oil-exposed sleeves.
- Selection uses TRAIN ONLY; test metrics are written but not used to choose the winner.
- Objective penalizes benchmark underperformance, net exposure, concentration, turnover, and costs.
- Checkpoints every config and can resume/extend overnight runs.

Run from the project root (hormuz-alt-data-backtest/), e.g.:

python scripts/run_overnight_v2.py --input-dir data --out-dir results \
  --test-start 2026-05-01 --n-iter 3000 --checkpoint-every 1
"""

import argparse
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

from hormuz_lab import BacktestParams, FeatureParams, build_feature_panels, load_bundle_from_csv_dir, make_synthetic_hormuz_data
from hormuz_lab.backtest import compute_metrics, estimate_transaction_costs
from hormuz_lab.data import DataBundle, compute_usd_returns
from hormuz_lab.portfolio import apply_vol_target


# -----------------------------
# Config dataclasses
# -----------------------------


@dataclass(frozen=True)
class V2SignalParams:
    # Feature construction knobs from v1, exposed here so the search can mutate them.
    z_window: int = 20
    congestion_window: int = 10
    fx_momentum_window: int = 3
    brent_momentum_window: int = 5
    depletion_scale_days: float = 21.0
    transit_shift_days: float = 4.0
    buffer_multiplier: float = 1.0
    reserve_haircut: float = 0.5
    cpi_weight_mode: str = "stress"
    normalize_mode: str = "both"
    closure_date: str = "2026-02-28"

    # Signal weights. Positive means "more stress/underperformance" before crisis_beta_sign.
    w_landed: float = 1.0
    w_depletion: float = 0.3
    w_congestion: float = 0.8
    w_brent_wti: float = 0.5
    w_brent_momentum: float = 0.4
    w_fx_pressure: float = 0.4
    w_cpi_pressure: float = 0.1
    w_quality: float = 0.2
    w_incident: float = 0.6
    w_dark: float = 0.4
    w_protected_relief: float = 0.3
    w_sentiment_relief: float = 0.8

    # Asset-level overlay. Positive momentum can be interpreted either as resilience
    # or as overextension depending on sign; let search decide.
    asset_momentum_window: int = 5
    w_asset_momentum: float = 0.0
    w_oil_beta_overlay: float = 0.0


@dataclass(frozen=True)
class V2PortfolioParams:
    mode: str = "global_rank"  # global_rank, country_neutral_rank, sleeve_pair_rank, hybrid_rank, threshold
    long_frac: float = 0.30
    short_frac: float = 0.30
    gross: float = 1.0
    max_abs_weight: float = 0.08

    # Rebalance behavior. fixed uses rebalance_every. confidence and event can refresh sooner.
    rebalance_mode: str = "fixed"  # fixed, confidence, event
    rebalance_every: int = 3
    min_hold: int = 1
    max_hold: int = 10
    confidence_threshold: float = 0.75
    signal_change_threshold: float = 0.20
    event_confidence_threshold: float = 1.10

    # No-signal/cash controls.
    min_confidence_to_trade: float = 0.25
    min_active_names: int = 6

    # Optional book scaling.
    vol_target: float | None = None
    vol_lookback: int = 10
    max_leverage: float = 1.5


@dataclass(frozen=True)
class V2Config:
    signal: V2SignalParams
    portfolio: V2PortfolioParams
    backtest: BacktestParams
    objective: str = "v2_robust_active"

    def to_flat_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {"objective": self.objective}
        out.update({f"signal__{k}": v for k, v in asdict(self.signal).items()})
        out.update({f"portfolio__{k}": v for k, v in asdict(self.portfolio).items()})
        out.update({f"backtest__{k}": v for k, v in self.backtest.to_dict().items()})
        return out


# -----------------------------
# Sampling helpers
# -----------------------------


def _draw(rng: np.random.Generator, spec: Any) -> Any:
    if isinstance(spec, list):
        return spec[int(rng.integers(0, len(spec)))]
    if isinstance(spec, tuple) and len(spec) == 2:
        lo, hi = spec
        if isinstance(lo, int) and isinstance(hi, int):
            return int(rng.integers(lo, hi + 1))
        return float(rng.uniform(float(lo), float(hi)))
    return spec


def default_v2_search_space(quick: bool = False) -> dict[str, Any]:
    # Rebalance deliberately bounded to 1-10 because this is a short crisis regime.
    # If the best lands on 10, expand later, but do not start with fortnightly equity-fund drift.
    base = {
        "signal__z_window": [5, 8, 10, 15, 20, 30],
        "signal__congestion_window": [5, 7, 10],
        "signal__fx_momentum_window": [1, 2, 3, 5],
        "signal__brent_momentum_window": [1, 2, 3, 5, 7],
        "signal__depletion_scale_days": (5.0, 35.0),
        "signal__transit_shift_days": (-2.0, 6.0),
        "signal__buffer_multiplier": (0.4, 1.3),
        "signal__reserve_haircut": (0.25, 1.0),
        "signal__cpi_weight_mode": ["stress", "ignore"],
        "signal__normalize_mode": ["both", "cross_section", "time"],
        "signal__w_landed": (0.0, 2.5),
        "signal__w_depletion": (0.0, 2.0),
        "signal__w_congestion": (0.0, 2.0),
        "signal__w_brent_wti": (0.0, 2.0),
        "signal__w_brent_momentum": (0.0, 1.5),
        "signal__w_fx_pressure": (0.0, 1.5),
        "signal__w_cpi_pressure": (0.0, 0.8),
        "signal__w_quality": (0.0, 1.0),
        "signal__w_incident": (0.0, 2.0),
        "signal__w_dark": (0.0, 1.5),
        "signal__w_protected_relief": (0.0, 1.5),
        "signal__w_sentiment_relief": (0.0, 2.0),
        "signal__asset_momentum_window": [2, 3, 5, 8, 10],
        "signal__w_asset_momentum": (-1.0, 1.0),
        "signal__w_oil_beta_overlay": (-1.0, 1.0),
        "portfolio__mode": ["global_rank", "country_neutral_rank", "sleeve_pair_rank", "hybrid_rank", "threshold"],
        "portfolio__long_frac": [0.20, 0.30, 0.40],
        "portfolio__short_frac": [0.20, 0.30, 0.40],
        "portfolio__gross": (0.5, 1.6),
        "portfolio__max_abs_weight": [0.03, 0.05, 0.08, 0.10, 0.12, 0.15],
        "portfolio__rebalance_mode": ["fixed", "confidence", "event"],
        "portfolio__rebalance_every": [1, 2, 3, 4, 5, 7, 10],
        "portfolio__min_hold": [1, 2, 3],
        "portfolio__max_hold": [3, 5, 7, 10],
        "portfolio__confidence_threshold": (0.35, 1.50),
        "portfolio__signal_change_threshold": (0.05, 0.75),
        "portfolio__event_confidence_threshold": (0.60, 1.80),
        "portfolio__min_confidence_to_trade": (0.05, 0.80),
        "portfolio__min_active_names": [4, 6, 8, 10, 12],
        "portfolio__vol_target": [None, 0.08, 0.12, 0.16, 0.20],
        "backtest__slippage_multiplier": (0.8, 2.0),
        "backtest__borrow_cost_multiplier": (0.8, 2.0),
    }
    if quick:
        base["portfolio__mode"] = ["country_neutral_rank", "hybrid_rank", "global_rank"]
        base["portfolio__rebalance_mode"] = ["fixed", "confidence"]
        base["portfolio__rebalance_every"] = [1, 2, 3, 5]
    return base


def sample_v2_config(base: V2Config, search_space: dict[str, Any], rng: np.random.Generator) -> V2Config:
    s = dict(asdict(base.signal))
    p = dict(asdict(base.portfolio))
    b = base.backtest.to_dict()
    objective = base.objective
    for key, spec in search_space.items():
        value = _draw(rng, spec)
        if key == "objective":
            objective = value
        elif key.startswith("signal__"):
            s[key.replace("signal__", "")] = value
        elif key.startswith("portfolio__"):
            p[key.replace("portfolio__", "")] = value
        elif key.startswith("backtest__"):
            b[key.replace("backtest__", "")] = value
        else:
            raise ValueError(f"Unknown search-space key: {key}")
    if p["min_hold"] > p["max_hold"]:
        p["min_hold"], p["max_hold"] = p["max_hold"], p["min_hold"]
    return V2Config(V2SignalParams(**s), V2PortfolioParams(**p), BacktestParams(**b), objective)


# -----------------------------
# Signal construction
# -----------------------------


def signal_params_to_feature_params(v: V2SignalParams) -> FeatureParams:
    return FeatureParams(
        closure_date=v.closure_date,
        z_window=v.z_window,
        congestion_window=v.congestion_window,
        fx_momentum_window=v.fx_momentum_window,
        brent_momentum_window=v.brent_momentum_window,
        depletion_scale_days=v.depletion_scale_days,
        transit_shift_days=v.transit_shift_days,
        buffer_multiplier=v.buffer_multiplier,
        reserve_haircut=v.reserve_haircut,
        cpi_weight_mode=v.cpi_weight_mode,
        normalize_mode=v.normalize_mode,
        w_landed=v.w_landed,
        w_depletion=v.w_depletion,
        w_congestion=v.w_congestion,
        w_brent_wti=v.w_brent_wti,
        w_brent_momentum=v.w_brent_momentum,
        w_fx_pressure=v.w_fx_pressure,
        w_cpi_pressure=v.w_cpi_pressure,
        w_quality=v.w_quality,
        w_incident=v.w_incident,
        w_dark=v.w_dark,
        w_protected_relief=v.w_protected_relief,
        w_sentiment_relief=v.w_sentiment_relief,
    )


def _cross_sectional_z(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=0).replace(0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0).replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_v2_signal(bundle: DataBundle, params: V2SignalParams) -> pd.DataFrame:
    b = bundle.aligned()
    fp = signal_params_to_feature_params(params)
    panels = build_feature_panels(b, fp)
    assets = b.assets()

    # Positive raw stress = harmed by crisis unless crisis_beta_sign flips it.
    weights = {
        "landed": params.w_landed,
        "depletion": params.w_depletion,
        "congestion": params.w_congestion,
        "brent_wti": params.w_brent_wti,
        "brent_momentum": params.w_brent_momentum,
        "fx_pressure": params.w_fx_pressure,
        "cpi_pressure": params.w_cpi_pressure,
        "quality": params.w_quality,
        "incident": params.w_incident,
        "dark": params.w_dark,
        "protected_relief": -params.w_protected_relief,
        "sentiment_relief": -params.w_sentiment_relief,
    }
    signal = pd.DataFrame(0.0, index=b.prices_local.index, columns=assets)
    for name, weight in weights.items():
        if name in panels:
            signal = signal.add(weight * panels[name].reindex_like(signal).fillna(0.0), fill_value=0.0)

    meta = b.meta.set_index("ticker").reindex(assets)
    # +1 means the ticker is harmed by Hormuz stress; -1 means it benefits from it.
    # If absent, infer from role/sleeve: exporters/oil producers tend to benefit, consumers tend to suffer.
    if "crisis_beta_sign" in meta.columns:
        sign = meta["crisis_beta_sign"].astype(float).replace(0, np.nan)
    else:
        sign = pd.Series(np.nan, index=assets, dtype=float)
    if "sleeve" in meta.columns:
        sleeve = meta["sleeve"].astype(str).str.lower()
        sign = sign.fillna(pd.Series(np.where(sleeve.str.contains("oil|energy|producer|beneficiary"), -1.0, 1.0), index=assets))
    if "role" in meta.columns:
        role = meta["role"].astype(str).str.lower()
        sign = sign.fillna(pd.Series(np.where(role.eq("exporter"), -1.0, np.where(role.eq("neutral"), 0.5, 1.0)), index=assets))
    sign = sign.fillna(1.0).clip(-1.5, 1.5)
    signal = signal.mul(sign, axis=1)

    # Optional asset-specific momentum overlay. Positive recent return can be resilience or overextension.
    if abs(params.w_asset_momentum) > 1e-12:
        asset_ret = compute_usd_returns(b.prices_local, b.fx_usd_per_local)
        mom = asset_ret.rolling(params.asset_momentum_window, min_periods=max(2, params.asset_momentum_window // 2)).sum()
        signal = signal.add(params.w_asset_momentum * _cross_sectional_z(mom), fill_value=0.0)

    # Optional oil-beta overlay: brent momentum times each asset's declared oil beta sign.
    if abs(params.w_oil_beta_overlay) > 1e-12:
        brent_mom = b.brent.pct_change(params.brent_momentum_window).reindex(b.prices_local.index).fillna(0.0)
        oil_beta = meta.get("oil_beta", pd.Series(0.0, index=assets)).astype(float).reindex(assets).fillna(0.0)
        overlay = pd.DataFrame({a: brent_mom * oil_beta.loc[a] for a in assets}, index=b.prices_local.index)
        signal = signal.add(params.w_oil_beta_overlay * _cross_sectional_z(overlay), fill_value=0.0)

    return _cross_sectional_z(signal).fillna(0.0)


# -----------------------------
# Portfolio construction v2
# -----------------------------


def _confidence(row: pd.Series) -> float:
    valid = row.replace([np.inf, -np.inf], np.nan).dropna()
    if len(valid) < 2:
        return 0.0
    return float(valid.quantile(0.90) - valid.quantile(0.10))


def _allocate_capped_side(raw: pd.Series, target_gross: float, max_abs_weight: float, sign: int) -> pd.Series:
    """Allocate a side with exact target gross when feasible; otherwise capped max."""
    out = pd.Series(0.0, index=raw.index)
    names = raw[raw > 0].index
    if len(names) == 0 or target_gross <= 0:
        return out
    # Start proportional to raw, then iteratively cap and redistribute.
    weights = raw.loc[names].astype(float).clip(lower=0)
    if weights.sum() <= 0:
        weights[:] = 1.0
    remaining = set(names)
    remaining_gross = float(target_gross)
    capped: dict[str, float] = {}
    for _ in range(len(names) + 2):
        if not remaining:
            break
        rem = list(remaining)
        base = weights.loc[rem]
        alloc = base / base.sum() * remaining_gross if base.sum() > 0 else pd.Series(remaining_gross / len(rem), index=rem)
        over = alloc[alloc > max_abs_weight]
        if over.empty:
            for k, v in alloc.items():
                capped[k] = float(v)
            remaining.clear()
            break
        for k in over.index:
            capped[k] = float(max_abs_weight)
            remaining.remove(k)
            remaining_gross -= max_abs_weight
        if remaining_gross <= 1e-12:
            break
    for k, v in capped.items():
        out.loc[k] = sign * max(0.0, v)
    return out


def _rank_one_row(row: pd.Series, params: V2PortfolioParams, names: Iterable[str] | None = None) -> pd.Series:
    if names is not None:
        valid = row.loc[list(names)].replace([np.inf, -np.inf], np.nan).dropna()
    else:
        valid = row.replace([np.inf, -np.inf], np.nan).dropna()
    w = pd.Series(0.0, index=row.index)
    n = len(valid)
    if n < max(2, params.min_active_names):
        return w
    if _confidence(valid) < params.min_confidence_to_trade:
        return w
    n_long = max(1, int(math.floor(n * params.long_frac)))
    n_short = max(1, int(math.floor(n * params.short_frac)))
    if n_long + n_short > n:
        return w
    lows = valid.nsmallest(n_long)
    highs = valid.nlargest(n_short)
    # Lower stress = long. Higher stress = short.
    long_raw = pd.Series(0.0, index=row.index)
    short_raw = pd.Series(0.0, index=row.index)
    # Stronger conviction names get more raw weight before capping.
    long_raw.loc[lows.index] = (valid.median() - lows).clip(lower=1e-6)
    short_raw.loc[highs.index] = (highs - valid.median()).clip(lower=1e-6)
    long_side = _allocate_capped_side(long_raw, params.gross / 2.0, params.max_abs_weight, sign=+1)
    short_side = _allocate_capped_side(short_raw, params.gross / 2.0, params.max_abs_weight, sign=-1)
    return long_side + short_side


def _threshold_one_row(row: pd.Series, params: V2PortfolioParams) -> pd.Series:
    valid = row.replace([np.inf, -np.inf], np.nan).dropna()
    w = pd.Series(0.0, index=row.index)
    if len(valid) < max(2, params.min_active_names) or _confidence(valid) < params.min_confidence_to_trade:
        return w
    z = (valid - valid.mean()) / (valid.std(ddof=0) + 1e-9)
    lows = z[z < -params.confidence_threshold]
    highs = z[z > params.confidence_threshold]
    if len(lows) == 0 or len(highs) == 0:
        return w
    long_raw = pd.Series(0.0, index=row.index)
    short_raw = pd.Series(0.0, index=row.index)
    long_raw.loc[lows.index] = (-lows).clip(lower=1e-6)
    short_raw.loc[highs.index] = highs.clip(lower=1e-6)
    return _allocate_capped_side(long_raw, params.gross / 2.0, params.max_abs_weight, +1) + _allocate_capped_side(short_raw, params.gross / 2.0, params.max_abs_weight, -1)


def _country_neutral_row(row: pd.Series, meta: pd.DataFrame, params: V2PortfolioParams) -> pd.Series:
    w = pd.Series(0.0, index=row.index)
    if "country" not in meta.columns:
        return _rank_one_row(row, params)
    countries = meta["country"].dropna().unique().tolist()
    active_groups = []
    group_weights = []
    # Build small dollar-neutral sleeves inside each country.
    for country in countries:
        names = meta.index[meta["country"].eq(country)].intersection(row.index)
        if len(names) < 4:
            continue
        # Use unit-gross inside each group, then scale active groups evenly.
        pp = V2PortfolioParams(**{**asdict(params), "gross": 1.0, "max_abs_weight": min(params.max_abs_weight, 0.25)})
        gw = _rank_one_row(row, pp, names=names)
        if gw.abs().sum() > 1e-9:
            active_groups.append(country)
            group_weights.append(gw)
    if not group_weights:
        return w
    gross_per_group = params.gross / len(group_weights)
    for gw in group_weights:
        if gw.abs().sum() > 1e-12:
            w = w.add(gw / gw.abs().sum() * gross_per_group, fill_value=0.0)
    # Final true neutrality globally.
    return _true_dollar_neutral(w, params.gross, params.max_abs_weight)


def _sleeve_pair_row(row: pd.Series, meta: pd.DataFrame, params: V2PortfolioParams) -> pd.Series:
    # Designed for 5 oil-exposed and 5 non-oil-exposed names per country.
    # It still ranks individual names, but only within countries that have both sleeves.
    if "country" not in meta.columns or "sleeve" not in meta.columns:
        return _country_neutral_row(row, meta, params)
    w = pd.Series(0.0, index=row.index)
    group_weights = []
    for country, g in meta.groupby("country"):
        names = g.index.intersection(row.index)
        sleeves = g.loc[names, "sleeve"].astype(str).str.lower()
        if len(names) < 4 or sleeves.nunique() < 2:
            continue
        pp = V2PortfolioParams(**{**asdict(params), "gross": 1.0, "max_abs_weight": min(params.max_abs_weight, 0.25)})
        gw = _rank_one_row(row, pp, names=names)
        if gw.abs().sum() > 1e-9:
            group_weights.append(gw)
    if not group_weights:
        return _country_neutral_row(row, meta, params)
    gross_per_group = params.gross / len(group_weights)
    for gw in group_weights:
        w = w.add(gw / gw.abs().sum() * gross_per_group, fill_value=0.0)
    return _true_dollar_neutral(w, params.gross, params.max_abs_weight)


def _true_dollar_neutral(w: pd.Series, gross: float, max_abs_weight: float) -> pd.Series:
    # Enforce after capping, not before. No accidental +48% net long book.
    long_raw = w.clip(lower=0)
    short_raw = w.clip(upper=0).abs()
    if long_raw.sum() <= 1e-12 or short_raw.sum() <= 1e-12:
        return pd.Series(0.0, index=w.index)
    long_side = _allocate_capped_side(long_raw, gross / 2.0, max_abs_weight, +1)
    short_side = _allocate_capped_side(short_raw, gross / 2.0, max_abs_weight, -1)
    return long_side + short_side


def _target_weights_daily(signal: pd.DataFrame, meta: pd.DataFrame, params: V2PortfolioParams) -> pd.DataFrame:
    weights = pd.DataFrame(0.0, index=signal.index, columns=signal.columns)
    meta = meta.set_index("ticker").reindex(signal.columns) if "ticker" in meta.columns else meta.reindex(signal.columns)
    for dt, row in signal.iterrows():
        if params.mode == "global_rank":
            w = _rank_one_row(row, params)
        elif params.mode == "country_neutral_rank":
            w = _country_neutral_row(row, meta, params)
        elif params.mode == "sleeve_pair_rank":
            w = _sleeve_pair_row(row, meta, params)
        elif params.mode == "hybrid_rank":
            w1 = _rank_one_row(row, V2PortfolioParams(**{**asdict(params), "gross": params.gross / 2.0}))
            w2 = _country_neutral_row(row, meta, V2PortfolioParams(**{**asdict(params), "gross": params.gross / 2.0}))
            w = _true_dollar_neutral(w1.add(w2, fill_value=0.0), params.gross, params.max_abs_weight)
        elif params.mode == "threshold":
            w = _threshold_one_row(row, params)
            w = _true_dollar_neutral(w, params.gross, params.max_abs_weight)
        else:
            raise ValueError(f"Unknown v2 portfolio mode: {params.mode}")
        weights.loc[dt] = w.reindex(signal.columns).fillna(0.0)
    return weights


def _apply_rebalance_logic(target: pd.DataFrame, signal: pd.DataFrame, params: V2PortfolioParams) -> pd.DataFrame:
    if target.empty:
        return target
    held = pd.DataFrame(0.0, index=target.index, columns=target.columns)
    last_w = pd.Series(0.0, index=target.columns)
    last_signal = signal.iloc[0] * 0.0
    days_since = 10_000
    for i, dt in enumerate(target.index):
        row = signal.loc[dt]
        conf = _confidence(row)
        sig_delta = float((row - last_signal).abs().mean()) if i > 0 else np.inf
        must = i == 0 or days_since >= max(1, params.max_hold)
        if params.rebalance_mode == "fixed":
            do_rebalance = must or (i % max(1, params.rebalance_every) == 0)
        elif params.rebalance_mode == "confidence":
            do_rebalance = must or (
                days_since >= params.min_hold
                and conf >= params.confidence_threshold
                and sig_delta >= params.signal_change_threshold
            )
        elif params.rebalance_mode == "event":
            # During strong event/confidence days, allow faster refresh; otherwise obey the fixed cadence.
            eventish = conf >= params.event_confidence_threshold
            do_rebalance = must or (eventish and days_since >= params.min_hold) or (i % max(1, params.rebalance_every) == 0)
        else:
            raise ValueError(f"Unknown rebalance mode: {params.rebalance_mode}")
        if do_rebalance:
            last_w = target.loc[dt]
            last_signal = row
            days_since = 0
        else:
            days_since += 1
        held.loc[dt] = last_w
    return held


def signal_to_weights_v2(signal: pd.DataFrame, meta: pd.DataFrame, params: V2PortfolioParams, asset_returns: pd.DataFrame | None = None) -> pd.DataFrame:
    target = _target_weights_daily(signal, meta, params)
    weights = _apply_rebalance_logic(target, signal, params)
    # Apply vol targeting only after rebalance/hold logic.
    if asset_returns is not None and params.vol_target is not None:
        weights = apply_vol_target(weights, asset_returns, params.vol_target, params.vol_lookback, params.max_leverage)
        # Re-enforce neutrality after vol scaling/caps because scaling should not create side imbalance.
        weights = weights.apply(lambda w: _true_dollar_neutral(w, params.gross * min(params.max_leverage, 1.0), params.max_abs_weight), axis=1)
    return weights.fillna(0.0)


# -----------------------------
# Backtest/evaluation
# -----------------------------


def run_backtest_v2(bundle: DataBundle, signal: pd.DataFrame, params: V2PortfolioParams, backtest: BacktestParams) -> dict[str, Any]:
    b = bundle.aligned()
    asset_ret = compute_usd_returns(b.prices_local, b.fx_usd_per_local)
    signal = signal.reindex_like(asset_ret).fillna(0.0)
    weights = signal_to_weights_v2(signal, b.meta, params, asset_returns=asset_ret)
    costs = estimate_transaction_costs(weights, b.spread_bps, b.borrow_bps, backtest)
    gross_pnl = weights.shift(1).fillna(0.0) * asset_ret
    net_pnl = gross_pnl - costs
    returns = net_pnl.sum(axis=1).rename("strategy_return")
    equity = (1.0 + returns).cumprod().rename("equity")
    turnover = weights.diff().abs().sum(axis=1).fillna(weights.abs().sum(axis=1)).rename("turnover")
    return {
        "returns": returns,
        "equity": equity,
        "weights": weights,
        "gross_pnl": gross_pnl,
        "costs": costs,
        "turnover": turnover,
        "asset_returns_usd": asset_ret,
    }


def _slice_series(s: pd.Series, start: str | None = None, end: str | None = None) -> pd.Series:
    if start is None and end is None:
        return s
    return s.loc[start:end]


def _slice_frame(df: pd.DataFrame, start: str | None = None, end: str | None = None) -> pd.DataFrame:
    if start is None and end is None:
        return df
    return df.loc[start:end]


def _more_diagnostics(result: dict[str, Any], returns: pd.Series, weights: pd.DataFrame) -> dict[str, float]:
    net = weights.sum(axis=1)
    gross = weights.abs().sum(axis=1)
    max_abs = weights.abs().max(axis=1)
    hhi = (weights.abs().div(gross.replace(0, np.nan), axis=0).pow(2).sum(axis=1)).replace([np.inf, -np.inf], np.nan)
    return {
        "mean_turnover": float(result["turnover"].reindex(returns.index).mean()),
        "total_cost": float(result["costs"].sum(axis=1).reindex(returns.index).sum()),
        "mean_abs_net_exposure": float(net.reindex(returns.index).abs().mean()),
        "mean_gross_exposure": float(gross.reindex(returns.index).mean()),
        "mean_max_abs_weight": float(max_abs.reindex(returns.index).mean()),
        "mean_concentration_hhi": float(hhi.reindex(returns.index).mean()),
        "nonzero_weight_days": float((gross.reindex(returns.index) > 1e-9).mean()),
    }


def score_metrics(metrics: dict[str, float]) -> float:
    sharpe = metrics.get("sharpe", 0.0)
    calmar = metrics.get("calmar", 0.0)
    total = metrics.get("total_return", 0.0)
    active = metrics.get("active_total_return", 0.0)
    info = metrics.get("information_ratio", 0.0)
    dd = abs(metrics.get("max_drawdown", 0.0))
    turnover = metrics.get("mean_turnover", 0.0)
    cost = metrics.get("total_cost", 0.0)
    net = metrics.get("mean_abs_net_exposure", 0.0)
    conc = metrics.get("mean_concentration_hhi", 0.0)
    active_days = metrics.get("nonzero_weight_days", 1.0)
    vals = [sharpe, calmar, total, active, info, dd, turnover, cost, net, conc, active_days]
    vals = [0.0 if not np.isfinite(v) else float(v) for v in vals]
    sharpe, calmar, total, active, info, dd, turnover, cost, net, conc, active_days = vals
    # Conservative: rewards absolute quality and active quality; strongly penalizes accidental equity-fund behavior.
    return float(
        0.35 * sharpe
        + 0.20 * calmar
        + 5.0 * total
        + 4.0 * active
        + 0.25 * info
        - 4.0 * dd
        - 0.25 * turnover
        - 8.0 * cost
        - 3.0 * net
        - 0.5 * conc
        - 0.25 * max(0.0, 0.20 - active_days)
    )


def evaluate_v2(bundle: DataBundle, config: V2Config, train_end: str | None, test_start: str | None) -> tuple[dict[str, Any], dict[str, Any]]:
    signal = build_v2_signal(bundle, config.signal)
    result = run_backtest_v2(bundle, signal, config.portfolio, config.backtest)
    bret = bundle.benchmark.pct_change().fillna(0.0) if bundle.benchmark is not None else None

    full_ret = result["returns"]
    weights = result["weights"]
    if test_start is None and train_end is None:
        # Default: last 20% as diagnostic test.
        dates = full_ret.index
        test_start = str(dates[int(len(dates) * 0.80)].date())
        train_end = str(dates[max(0, int(len(dates) * 0.80) - 1)].date())
    elif test_start is not None and train_end is None:
        ts = pd.Timestamp(test_start)
        before = full_ret.index[full_ret.index < ts]
        train_end = str(before[-1].date()) if len(before) else None
    elif train_end is not None and test_start is None:
        te = pd.Timestamp(train_end)
        after = full_ret.index[full_ret.index > te]
        test_start = str(after[0].date()) if len(after) else None

    train_ret = _slice_series(full_ret, end=train_end)
    test_ret = _slice_series(full_ret, start=test_start) if test_start is not None else pd.Series(dtype=float)
    full_metrics = compute_metrics(full_ret, bret, config.backtest.annualization)
    train_metrics = compute_metrics(train_ret, _slice_series(bret, end=train_end) if bret is not None else None, config.backtest.annualization)
    test_metrics = compute_metrics(test_ret, _slice_series(bret, start=test_start) if bret is not None and test_start is not None else None, config.backtest.annualization)

    train_metrics.update(_more_diagnostics(result, train_ret, _slice_frame(weights, end=train_end)))
    test_metrics.update(_more_diagnostics(result, test_ret, _slice_frame(weights, start=test_start) if test_start is not None else weights.iloc[0:0]))
    full_metrics.update(_more_diagnostics(result, full_ret, weights))

    train_score = score_metrics(train_metrics)
    row = {
        **config.to_flat_dict(),
        "train_end": train_end,
        "test_start": test_start,
        "selection_score": train_score,
        **{f"train_{k}": v for k, v in train_metrics.items()},
        **{f"test_{k}": v for k, v in test_metrics.items()},
        **{f"full_{k}": v for k, v in full_metrics.items()},
    }
    artifacts = {"signal": signal, **result, "train_metrics": train_metrics, "test_metrics": test_metrics, "full_metrics": full_metrics}
    return row, artifacts


# -----------------------------
# IO/checkpointing
# -----------------------------


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_best(out_dir: Path, row: dict[str, Any], artifacts: dict[str, Any], prefix: str = "best_v2") -> None:
    with open(out_dir / f"{prefix}_config.json", "w", encoding="utf-8") as f:
        json.dump({k: _json_safe(v) for k, v in row.items() if "__" in k or k in {"objective", "selection_score", "train_end", "test_start"}}, f, indent=2)
    pd.Series({k: v for k, v in row.items() if not isinstance(v, (dict, list, pd.DataFrame, pd.Series))}).to_csv(out_dir / f"{prefix}_row.csv")
    pd.Series(artifacts["train_metrics"]).to_csv(out_dir / f"{prefix}_train_metrics.csv")
    pd.Series(artifacts["test_metrics"]).to_csv(out_dir / f"{prefix}_test_metrics.csv")
    pd.Series(artifacts["full_metrics"]).to_csv(out_dir / f"{prefix}_full_metrics.csv")
    artifacts["returns"].to_csv(out_dir / f"{prefix}_returns.csv")
    artifacts["equity"].to_csv(out_dir / f"{prefix}_equity.csv")
    artifacts["weights"].to_csv(out_dir / f"{prefix}_weights.csv")
    artifacts["signal"].to_csv(out_dir / f"{prefix}_signal.csv")
    artifacts["gross_pnl"].to_csv(out_dir / f"{prefix}_gross_pnl.csv")
    artifacts["costs"].to_csv(out_dir / f"{prefix}_costs.csv")


def rows_to_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    if "selection_score" in df.columns:
        df = df.sort_values("selection_score", ascending=False, na_position="last")
    return df.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run overnight v2 Hormuz market architecture search.")
    ap.add_argument("--input-dir", type=str, default=None, help="Data folder. Use data_sleeves for stock-level universe.")
    ap.add_argument("--out-dir", type=str, default="outputs_v2_overnight")
    ap.add_argument("--n-iter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-start", type=str, default=None, help="True forward diagnostic start, e.g. 2026-05-01.")
    ap.add_argument("--train-end", type=str, default=None, help="Optional train end. If omitted, inferred as prior day before test-start.")
    ap.add_argument("--closure-date", type=str, default="2026-02-28")
    ap.add_argument("--checkpoint-every", type=int, default=1)
    ap.add_argument("--best-every", type=int, default=10)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", action="store_true", help="Smaller search space for shakedown runs.")
    ap.add_argument("--synthetic-days", type=int, default=160)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "v2_parameter_search_checkpoint.csv"
    top_path = out_dir / "v2_parameter_search_top50_checkpoint.csv"
    heartbeat = out_dir / "v2_heartbeat.txt"

    if args.input_dir:
        bundle = load_bundle_from_csv_dir(args.input_dir)
        print(f"Loaded data from {args.input_dir}: {len(bundle.prices_local)} days, {len(bundle.assets())} assets")
    else:
        bundle = make_synthetic_hormuz_data(seed=args.seed, n_days=args.synthetic_days)
        print("No input dir supplied. Running synthetic smoke-test bundle.")

    base = V2Config(
        signal=V2SignalParams(closure_date=args.closure_date),
        portfolio=V2PortfolioParams(),
        backtest=BacktestParams(),
    )
    space = default_v2_search_space(quick=args.quick)
    rng = np.random.default_rng(args.seed)

    rows: list[dict[str, Any]] = []
    start_i = 0
    if args.resume and ckpt_path.exists():
        old = pd.read_csv(ckpt_path)
        rows = old.to_dict("records")
        start_i = len(rows)
        # Advance RNG to same point so extension is deterministic.
        for _ in range(start_i):
            _ = sample_v2_config(base, space, rng)
        print(f"Resuming from {start_i} existing configs; target total {args.n_iter}")

    best_score = max([r.get("selection_score", -np.inf) for r in rows], default=-np.inf)
    t0 = time.time()

    for i in range(start_i, args.n_iter):
        config = sample_v2_config(base, space, rng)
        row: dict[str, Any]
        artifacts: dict[str, Any] | None = None
        try:
            row, artifacts = evaluate_v2(bundle, config, train_end=args.train_end, test_start=args.test_start)
            row["config_index"] = i + 1
            row["error"] = None
        except Exception as exc:
            row = {**config.to_flat_dict(), "config_index": i + 1, "selection_score": -np.inf, "error": repr(exc)}
        rows.append(row)

        improved = row.get("selection_score", -np.inf) > best_score
        if improved:
            best_score = float(row.get("selection_score", -np.inf))
        if artifacts is not None and (improved or (i + 1) % max(1, args.best_every) == 0):
            # Write current global best if possible. If the just-evaluated config is not best, rebuild best at end only.
            if improved:
                write_best(out_dir, row, artifacts, prefix="best_v2")

        if (i + 1) % max(1, args.checkpoint_every) == 0 or i + 1 == args.n_iter:
            df = rows_to_frame(rows)
            df.to_csv(ckpt_path, index=False)
            df.head(50).to_csv(top_path, index=False)
            elapsed = max(1e-9, time.time() - t0)
            done_now = i + 1 - start_i
            sec_per = elapsed / max(1, done_now)
            eta = sec_per * max(0, args.n_iter - (i + 1))
            best_row = df.iloc[0].to_dict() if len(df) else {}
            hb = (
                f"completed={i+1}/{args.n_iter}\n"
                f"best_score={best_row.get('selection_score', np.nan)}\n"
                f"best_config_index={best_row.get('config_index', 'unknown')}\n"
                f"best_mode={best_row.get('portfolio__mode', 'unknown')}\n"
                f"best_rebalance={best_row.get('portfolio__rebalance_mode', 'unknown')}:{best_row.get('portfolio__rebalance_every', 'unknown')}\n"
                f"avg_seconds_per_config={sec_per:.3f}\n"
                f"eta_seconds={eta:.1f}\n"
                f"last_error={row.get('error')}\n"
            )
            heartbeat.write_text(hb, encoding="utf-8")
            print(hb.replace("\n", " | "))

    final = rows_to_frame(rows)
    final.to_csv(out_dir / "v2_parameter_search_results.csv", index=False)

    # Rebuild and write final best artifacts even if it came from a resumed checkpoint.
    if len(final):
        best = final.iloc[0].to_dict()
        s_kwargs = {k.replace("signal__", ""): best[k] for k in best if k.startswith("signal__") and pd.notna(best[k])}
        p_kwargs = {k.replace("portfolio__", ""): best[k] for k in best if k.startswith("portfolio__") and pd.notna(best[k])}
        b_kwargs = {k.replace("backtest__", ""): best[k] for k in best if k.startswith("backtest__") and pd.notna(best[k])}
        # CSV roundtrip makes Nones awkward.
        if "vol_target" in p_kwargs and str(p_kwargs["vol_target"]).lower() in {"nan", "none", ""}:
            p_kwargs["vol_target"] = None
        best_config = V2Config(V2SignalParams(**s_kwargs), V2PortfolioParams(**p_kwargs), BacktestParams(**b_kwargs), str(best.get("objective", "v2_robust_active")))
        row, artifacts = evaluate_v2(bundle, best_config, train_end=args.train_end, test_start=args.test_start)
        row["config_index"] = best.get("config_index")
        write_best(out_dir, row, artifacts, prefix="best_v2")
        print("\nFinal best:")
        print(pd.Series({k: row[k] for k in row if k.startswith("train_") or k in ["selection_score", "config_index"]}).head(40).round(4).to_string())
        print(f"\nWrote outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
