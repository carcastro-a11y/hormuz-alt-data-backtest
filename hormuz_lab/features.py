from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .data import DataBundle, monthly_to_daily


def _rolling_z(obj: pd.Series | pd.DataFrame, window: int, min_periods: int | None = None):
    if min_periods is None:
        min_periods = max(5, window // 2)
    mean = obj.rolling(window, min_periods=min_periods).mean()
    std = obj.rolling(window, min_periods=min_periods).std(ddof=0)
    return (obj - mean) / std.replace(0, np.nan)


def _cross_sectional_z(df: pd.DataFrame) -> pd.DataFrame:
    mean = df.mean(axis=1)
    std = df.std(axis=1, ddof=0).replace(0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)


def _broadcast(series: pd.Series, columns: list[str]) -> pd.DataFrame:
    return pd.DataFrame({c: series for c in columns}, index=series.index)


@dataclass(frozen=True)
class FeatureParams:
    """Knobs for turning raw crisis observations into country stress panels."""

    closure_date: str = "2026-02-28"
    z_window: int = 20
    congestion_window: int = 10
    fx_momentum_window: int = 5
    brent_momentum_window: int = 5
    depletion_scale_days: float = 30.0
    transit_shift_days: float = 0.0
    buffer_multiplier: float = 1.0
    reserve_haircut: float = 1.0
    cpi_weight_mode: str = "stress"  # stress, divisor, ignore
    normalize_mode: str = "both"  # time, cross_section, both, none

    # Handcrafted signal weights. Optimizer can mutate these.
    w_landed: float = 1.0
    w_depletion: float = 1.0
    w_congestion: float = 0.8
    w_brent_wti: float = 0.6
    w_brent_momentum: float = 0.4
    w_fx_pressure: float = 0.5
    w_cpi_pressure: float = 0.2
    w_quality: float = 0.3
    w_incident: float = 0.6
    w_dark: float = 0.4
    w_protected_relief: float = 0.4
    w_sentiment_relief: float = 0.8

    def to_dict(self) -> dict:
        return asdict(self)


def build_depletion_clock(
    index: pd.DatetimeIndex,
    closure_date: str,
    transit_days: pd.Series,
    buffer_days: pd.Series,
    transit_shift_days: float = 0.0,
    buffer_multiplier: float = 1.0,
    reserve_haircut: float = 1.0,
) -> pd.DataFrame:
    """Physical clock: zero until arrival delay and usable buffers are exhausted."""
    closure_ts = pd.Timestamp(closure_date)
    days_since = pd.Series((index - closure_ts).days, index=index, dtype=float)
    out = {}
    usable_buffer = buffer_days.astype(float) * buffer_multiplier * reserve_haircut
    for asset in transit_days.index:
        threshold = float(transit_days[asset]) + float(transit_shift_days) + float(usable_buffer[asset])
        out[asset] = np.maximum(0.0, days_since - threshold)
    return pd.DataFrame(out, index=index)


def build_feature_panels(bundle: DataBundle, params: FeatureParams) -> dict[str, pd.DataFrame]:
    """Create named country-level feature panels.

    Positive values mean more local stress for importers. Exporters are not flipped
    here; flipping happens in combine_handcrafted_signal so ML models can learn
    signs separately if desired.
    """
    b = bundle.aligned()
    assets = b.assets()
    meta = b.meta.set_index("ticker").loc[assets]
    idx = b.prices_local.index

    hormuz_share = meta["hormuz_share"].astype(float)
    import_dep = meta["oil_import_dependence"].astype(float)
    quality = meta["quality_penalty"].astype(float)
    exposure = hormuz_share * import_dep

    brent = b.brent.reindex(idx).ffill()
    wti = b.wti.reindex(idx).ffill()
    brent_wti = ((brent - wti) / wti.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)
    brent_mom = brent.pct_change(params.brent_momentum_window).replace([np.inf, -np.inf], np.nan)

    # Global maritime features. Missing columns are gracefully treated as zero.
    congestion = b.congestion.reindex(idx).ffill().copy()
    for col in [
        "transit_gap",
        "idling_count",
        "incident_dummy",
        "protected_transit_count",
        "dark_transit_indicator",
        "peace_sentiment_relief",
        "war_risk_proxy",
        "freight_proxy",
    ]:
        if col not in congestion.columns:
            congestion[col] = 0.0

    transit_gap_z = _rolling_z(congestion["transit_gap"], params.congestion_window).fillna(0.0)
    idling_z = _rolling_z(congestion["idling_count"], params.congestion_window).fillna(0.0)
    protected_z = _rolling_z(congestion["protected_transit_count"], params.congestion_window).fillna(0.0)
    dark = congestion["dark_transit_indicator"].fillna(0.0)
    incident = congestion["incident_dummy"].fillna(0.0)
    peace = congestion["peace_sentiment_relief"].fillna(0.0)
    war_risk = _rolling_z(congestion["war_risk_proxy"], params.congestion_window).fillna(0.0)
    freight = _rolling_z(congestion["freight_proxy"], params.congestion_window).fillna(0.0)

    depletion = build_depletion_clock(
        idx,
        params.closure_date,
        meta["transit_days"].astype(float),
        meta["effective_buffer_days"].astype(float),
        transit_shift_days=params.transit_shift_days,
        buffer_multiplier=params.buffer_multiplier,
        reserve_haircut=params.reserve_haircut,
    )
    depletion_scaled = depletion / max(params.depletion_scale_days, 1e-9)

    cpi_daily = monthly_to_daily(b.cpi_yoy, idx) / 100.0
    cpi_pressure = cpi_daily.copy()
    if params.cpi_weight_mode == "divisor":
        # Higher CPI means less additional surprise from the shock; uncommon, but testable.
        cpi_pressure = -cpi_pressure
    elif params.cpi_weight_mode == "ignore":
        cpi_pressure.loc[:, :] = 0.0

    # If USD per local currency falls, the local currency is weakening. Positive pressure.
    fx_pressure = -b.fx_usd_per_local.pct_change(params.fx_momentum_window).replace(
        [np.inf, -np.inf], np.nan
    )

    brent_wti_panel = _broadcast(brent_wti, assets).mul(exposure * (1 + quality), axis=1)
    brent_mom_panel = _broadcast(brent_mom, assets).mul(exposure, axis=1)
    congestion_panel = _broadcast(transit_gap_z + 0.5 * idling_z + war_risk + freight, assets).mul(
        exposure, axis=1
    )
    incident_panel = _broadcast(incident, assets).mul(exposure, axis=1)
    dark_panel = _broadcast(dark, assets).mul(exposure, axis=1)
    protected_relief_panel = _broadcast(protected_z, assets).mul(exposure, axis=1)
    sentiment_relief_panel = _broadcast(peace, assets).mul(exposure, axis=1)
    depletion_panel = depletion_scaled.mul(exposure, axis=1)
    quality_panel = _broadcast(brent_wti.fillna(0.0), assets).mul(exposure * quality, axis=1)

    # Landed cost approximates the report formula but keeps components separately testable.
    landed = (
        brent_wti_panel.fillna(0.0)
        + brent_mom_panel.fillna(0.0)
        + congestion_panel.fillna(0.0)
        + quality_panel.fillna(0.0)
        + depletion_panel.fillna(0.0)
    )

    panels = {
        "landed": landed,
        "depletion": depletion_panel,
        "congestion": congestion_panel,
        "brent_wti": brent_wti_panel,
        "brent_momentum": brent_mom_panel,
        "fx_pressure": fx_pressure,
        "cpi_pressure": cpi_pressure,
        "quality": quality_panel,
        "incident": incident_panel,
        "dark": dark_panel,
        "protected_relief": protected_relief_panel,
        "sentiment_relief": sentiment_relief_panel,
    }

    return {k: _normalize_panel(v, params) for k, v in panels.items()}


def _normalize_panel(panel: pd.DataFrame, params: FeatureParams) -> pd.DataFrame:
    out = panel.replace([np.inf, -np.inf], np.nan)
    if params.normalize_mode in {"time", "both"}:
        out = _rolling_z(out, params.z_window)
    if params.normalize_mode in {"cross_section", "both"}:
        out = _cross_sectional_z(out)
    if params.normalize_mode == "none":
        out = out.copy()
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def combine_handcrafted_signal(
    bundle: DataBundle,
    panels: dict[str, pd.DataFrame],
    params: FeatureParams,
    exporter_flip: bool = True,
) -> pd.DataFrame:
    """Weighted crisis-stress signal.

    Positive signal = asset/country is expected to underperform. The portfolio
    module usually shorts high signal names and longs low signal names.
    """
    assets = bundle.assets()
    signal = pd.DataFrame(0.0, index=bundle.prices_local.index, columns=assets)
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
    for name, weight in weights.items():
        if name in panels:
            signal = signal.add(weight * panels[name].reindex_like(signal).fillna(0.0), fill_value=0.0)

    if exporter_flip:
        meta = bundle.meta.set_index("ticker").loc[assets]
        exporter_assets = meta.index[meta["role"].astype(str).str.lower().eq("exporter")]
        neutral_assets = meta.index[meta["role"].astype(str).str.lower().eq("neutral")]
        signal.loc[:, exporter_assets] *= -1.0
        signal.loc[:, neutral_assets] *= 0.5

    return _cross_sectional_z(signal).fillna(0.0)


def _stack_wide(panel: pd.DataFrame) -> pd.Series:
    """Version-tolerant wide-to-long stack helper."""
    try:
        return panel.stack(future_stack=True)
    except TypeError:  # pandas < 2.1
        return panel.stack(dropna=False)


def feature_panel_to_long_frame(panels: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Stack feature panels to a date/ticker design matrix for sklearn models."""
    rows = []
    for name, panel in panels.items():
        s = _stack_wide(panel).rename(name)
        rows.append(s)
    X = pd.concat(rows, axis=1).replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X.index = X.index.set_names(["date", "ticker"])
    return X
