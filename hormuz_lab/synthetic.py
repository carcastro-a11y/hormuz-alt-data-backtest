from __future__ import annotations

import numpy as np
import pandas as pd

from .data import DataBundle


def make_synthetic_hormuz_data(seed: int = 7, n_days: int = 95) -> DataBundle:
    """Generate fake but structured data for smoke-testing the whole pipeline.

    The synthetic generator deliberately bakes in the report's thesis: exposed
    importers become vulnerable after their depletion clocks activate, exporters
    benefit, and peace headlines cause temporary relief even if physical transit
    remains impaired.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2026-02-02", periods=n_days)
    assets = ["EWJ", "EWY", "INDA", "EWG", "EPHE", "EWC", "EWZ", "EWA", "EWW", "SPY"]
    countries = ["Japan", "South Korea", "India", "Germany", "Philippines", "Canada", "Brazil", "Australia", "Mexico", "United States"]
    role = ["importer", "importer", "importer", "importer", "importer", "exporter", "exporter", "exporter", "neutral", "neutral"]
    hormuz_share = [0.78, 0.72, 0.58, 0.22, 0.66, 0.05, 0.03, 0.18, 0.08, 0.10]
    import_dep = [0.85, 0.90, 0.70, 0.55, 0.80, 0.15, 0.20, 0.35, 0.45, 0.25]
    transit = [18, 16, 9, 24, 14, 30, 28, 20, 26, 32]
    buffer = [18, 14, 10, 26, 7, 35, 25, 18, 14, 40]
    quality = [0.45, 0.55, 0.35, 0.30, 0.50, 0.05, 0.05, 0.10, 0.15, 0.10]

    meta = pd.DataFrame(
        {
            "ticker": assets,
            "country": countries,
            "role": role,
            "hormuz_share": hormuz_share,
            "oil_import_dependence": import_dep,
            "transit_days": transit,
            "effective_buffer_days": buffer,
            "quality_penalty": quality,
        }
    )

    t = np.arange(n_days)
    closure_idx = np.searchsorted(dates, pd.Timestamp("2026-02-28"))
    days_since = np.maximum(0, t - closure_idx)
    physical = 1 / (1 + np.exp(-(days_since - 20) / 6))
    peace_relief = np.exp(-0.5 * ((t - (closure_idx + 48)) / 4) ** 2)
    incident = ((t == closure_idx + 50) | (t == closure_idx + 33)).astype(float)
    dark = np.clip(physical + rng.normal(0, 0.10, n_days), 0, 1)

    brent_ret = rng.normal(0.0002, 0.018, n_days) + 0.008 * np.diff(np.r_[0, physical]) - 0.012 * np.diff(np.r_[0, peace_relief])
    wti_ret = rng.normal(0.0001, 0.014, n_days) + 0.004 * np.diff(np.r_[0, physical]) - 0.006 * np.diff(np.r_[0, peace_relief])
    brent = pd.Series(78 * np.cumprod(1 + brent_ret), index=dates, name="brent")
    wti = pd.Series(74 * np.cumprod(1 + wti_ret), index=dates, name="wti")

    congestion = pd.DataFrame(
        {
            "transit_gap": np.clip(0.05 + 0.88 * physical - 0.25 * peace_relief + rng.normal(0, 0.05, n_days), 0, 1),
            "idling_count": np.clip(20 + 260 * physical - 80 * peace_relief + rng.normal(0, 15, n_days), 0, None),
            "incident_dummy": incident,
            "protected_transit_count": np.clip(0.5 + 5 * peace_relief + rng.normal(0, 0.8, n_days), 0, None),
            "dark_transit_indicator": dark,
            "peace_sentiment_relief": peace_relief,
            "war_risk_proxy": np.clip(1 + 9 * physical + 3 * incident - 2 * peace_relief + rng.normal(0, 0.5, n_days), 0, None),
            "freight_proxy": np.clip(1 + 6 * physical - 1.5 * peace_relief + rng.normal(0, 0.4, n_days), 0, None),
        },
        index=dates,
    )

    prices = pd.DataFrame(index=dates, columns=assets, dtype=float)
    fx = pd.DataFrame(1.0, index=dates, columns=assets, dtype=float)
    spread = pd.DataFrame(6.0, index=dates, columns=assets, dtype=float)
    borrow = pd.DataFrame(80.0, index=dates, columns=assets, dtype=float)

    market = rng.normal(0.0004, 0.010, n_days) + 0.005 * peace_relief - 0.002 * physical
    for _, row in meta.iterrows():
        a = row["ticker"]
        exp = row["hormuz_share"] * row["oil_import_dependence"]
        dclock = np.maximum(0, days_since - row["transit_days"] - row["effective_buffer_days"]) / 25
        importer_hit = -0.010 * exp * dclock - 0.004 * exp * physical + 0.004 * exp * peace_relief
        exporter_boost = 0.008 * physical - 0.003 * peace_relief if row["role"] == "exporter" else 0.0
        neutral = 0.3 * market
        noise = rng.normal(0.0002, 0.014, n_days)
        ret = market + importer_hit + exporter_boost + neutral + noise
        prices[a] = 50 * np.cumprod(1 + ret)

        if row["role"] == "importer":
            fx_ret = -0.0015 * physical * row["oil_import_dependence"] + rng.normal(0, 0.003, n_days)
            fx[a] = np.cumprod(1 + fx_ret)
        elif row["role"] == "exporter":
            fx_ret = 0.0008 * physical + rng.normal(0, 0.003, n_days)
            fx[a] = np.cumprod(1 + fx_ret)

        spread[a] = 5 + 8 * physical * (0.5 + exp) + rng.normal(0, 0.5, n_days)
        borrow[a] = 60 + 80 * physical * (0.5 + exp)

    # Monthly CPI release dates. Keep release-date discipline.
    cpi_dates = pd.to_datetime(["2026-02-12", "2026-03-12", "2026-04-12", "2026-05-12", "2026-06-12"])
    cpi = pd.DataFrame(index=cpi_dates, columns=assets, dtype=float)
    for _, row in meta.iterrows():
        base = 2.5 + 2.5 * row["oil_import_dependence"]
        cpi[row["ticker"]] = base + np.linspace(0, 1.5 * row["hormuz_share"], len(cpi_dates)) + rng.normal(0, 0.15, len(cpi_dates))

    benchmark = pd.Series(100 * np.cumprod(1 + market + rng.normal(0, 0.004, n_days)), index=dates, name="benchmark")

    return DataBundle(prices, fx, cpi, meta, brent, wti, congestion, spread.clip(lower=2), borrow, benchmark).aligned()
