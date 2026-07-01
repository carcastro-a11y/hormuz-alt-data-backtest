from __future__ import annotations

"""Data sourcing helpers for the Hormuz Strategy Lab.

The goal is to build the CSV schema consumed by ``load_bundle_from_csv_dir``.
The functions are deliberately conservative: they cache raw pulls, fail loudly
for malformed API responses, and write simple CSVs that can be inspected by a
human before running a backtest.
"""

from dataclasses import dataclass
from pathlib import Path
import json
import os
import time
from typing import Iterable, Mapping
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests


PORTWATCH_DAILY_CHOKEPOINTS_URL = (
    "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
    "Daily_Chokepoints_Data/FeatureServer/0/query"
)
PORTWATCH_CHOKEPOINT_META_URL = (
    "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/"
    "PortWatch_chokepoints_database/FeatureServer/0/query"
)
FRED_OBS_URL = "https://api.stlouisfed.org/fred/series/observations"
WORLDBANK_INDICATOR_URL = "https://api.worldbank.org/v2/country/{countries}/indicator/{indicator}"
GDELT_DOC_URL = "https://api.gdeltproject.org/api/v2/doc/doc"


DEFAULT_TICKER_COUNTRY_MAP: dict[str, dict[str, str]] = {
    # Main import-stress cohort.
    "EWJ": {"country": "Japan", "iso3": "JPN", "role": "importer"},
    "EWY": {"country": "South Korea", "iso3": "KOR", "role": "importer"},
    "EWT": {"country": "Taiwan", "iso3": "TWN", "role": "importer"},
    "INDA": {"country": "India", "iso3": "IND", "role": "importer"},
    "EWS": {"country": "Singapore", "iso3": "SGP", "role": "importer"},
    "EWA": {"country": "Australia", "iso3": "AUS", "role": "neutral"},
    "EWG": {"country": "Germany", "iso3": "DEU", "role": "importer"},
    "EWU": {"country": "United Kingdom", "iso3": "GBR", "role": "importer"},
    "EWQ": {"country": "France", "iso3": "FRA", "role": "importer"},
    "EWI": {"country": "Italy", "iso3": "ITA", "role": "importer"},
    # Replacement-barrel / commodity-sensitive cohort.
    "EWC": {"country": "Canada", "iso3": "CAN", "role": "exporter"},
    "EWZ": {"country": "Brazil", "iso3": "BRA", "role": "exporter"},
    "EWW": {"country": "Mexico", "iso3": "MEX", "role": "neutral"},
    "EZA": {"country": "South Africa", "iso3": "ZAF", "role": "neutral"},
    "TUR": {"country": "Turkey", "iso3": "TUR", "role": "neutral"},
}

# FRED daily crude spot price proxies. These are EIA-origin series mirrored by FRED.
FRED_OIL_SERIES = {
    "brent": "DCOILBRENTEU",
    "wti": "DCOILWTICO",
}

# CPI maps vary by exact country definition. Keep this optional and editable.
# Users can pass a CSV with columns ticker,series_id if they want stricter mappings.
DEFAULT_FRED_CPI_SERIES_BY_TICKER: dict[str, str] = {
    "EWJ": "JPNCPIALLMINMEI",
    "EWY": "KORCPIALLMINMEI",
    "INDA": "INDCPIALLMINMEI",
    "EWG": "DEUCPIALLMINMEI",
    "EWU": "GBRCPIALLMINMEI",
    "EWQ": "FRACPIALLMINMEI",
    "EWI": "ITACPIALLMINMEI",
    "EWC": "CANCPIALLMINMEI",
    "EWZ": "BRACPIALLMINMEI",
    "EWA": "AUSCPIALLMINMEI",
    "EWW": "MEXCPIALLMINMEI",
    "EZA": "ZAFCPIALLMINMEI",
    "TUR": "TURCPIALLMINMEI",
}


@dataclass(frozen=True)
class SourceConfig:
    start: str = "2025-01-01"
    end: str | None = None
    crisis_start: str = "2026-02-28"
    baseline_start: str | None = None
    baseline_end: str | None = None
    portwatch_portid: str = "chokepoint14"  # Strait of Hormuz in PortWatch examples/search results.
    price_provider: str = "yfinance"  # yfinance or stooq
    tickers: tuple[str, ...] = (
        "EWJ",
        "EWY",
        "INDA",
        "EWG",
        "EWC",
        "EWZ",
        "EWA",
        "EWT",
        "EWS",
        "EWU",
    )
    fred_api_key: str | None = None
    gdelt_enabled: bool = True
    cache_dir: str | Path = "raw_cache"
    sleep_s: float = 0.15


def _to_date_string(value: str | None) -> str | None:
    if value is None:
        return None
    return pd.Timestamp(value).strftime("%Y-%m-%d")


def _request_json(url: str, params: Mapping[str, object], timeout: int = 60) -> dict:
    r = requests.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    try:
        return r.json()
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Expected JSON from {r.url}, got: {r.text[:500]}") from exc


def fetch_arcgis_features(
    url: str,
    where: str = "1=1",
    out_fields: str = "*",
    page_size: int = 1000,
    sleep_s: float = 0.1,
) -> pd.DataFrame:
    """Fetch an ArcGIS FeatureServer layer with resultOffset pagination."""
    rows: list[dict] = []
    offset = 0
    while True:
        params = {
            "where": where,
            "outFields": out_fields,
            "returnGeometry": "false",
            "resultOffset": offset,
            "resultRecordCount": page_size,
            "f": "json",
        }
        payload = _request_json(url, params)
        if "error" in payload:
            raise RuntimeError(f"ArcGIS error: {payload['error']}")
        features = payload.get("features", [])
        rows.extend([f.get("attributes", {}) for f in features])
        if len(features) < page_size:
            break
        offset += page_size
        time.sleep(sleep_s)
    return pd.DataFrame(rows)


def fetch_portwatch_chokepoint_meta() -> pd.DataFrame:
    """Fetch PortWatch chokepoint metadata and current vessel counts."""
    return fetch_arcgis_features(PORTWATCH_CHOKEPOINT_META_URL)


def fetch_portwatch_daily_chokepoint(
    portid: str = "chokepoint14",
    start: str | None = None,
    end: str | None = None,
    sleep_s: float = 0.1,
) -> pd.DataFrame:
    """Fetch daily chokepoint transit calls/trade-volume estimates from IMF PortWatch.

    PortWatch daily data are exposed through an ArcGIS FeatureServer. Date values
    are epoch milliseconds. The returned DataFrame is sorted by date and retains
    the raw count/capacity columns.
    """
    where = f"portid = '{portid}'"
    raw = fetch_arcgis_features(PORTWATCH_DAILY_CHOKEPOINTS_URL, where=where, sleep_s=sleep_s)
    if raw.empty:
        raise RuntimeError(f"No PortWatch rows returned for portid={portid!r}")
    raw["date"] = pd.to_datetime(raw["date"], unit="ms", errors="coerce").dt.normalize()
    raw = raw.dropna(subset=["date"]).sort_values("date")
    if start:
        raw = raw[raw["date"] >= pd.Timestamp(start)]
    if end:
        raw = raw[raw["date"] <= pd.Timestamp(end)]
    return raw.reset_index(drop=True)


def portwatch_to_congestion(
    raw: pd.DataFrame,
    crisis_start: str,
    baseline_start: str | None = None,
    baseline_end: str | None = None,
    count_col: str = "n_total",
) -> pd.DataFrame:
    """Turn raw PortWatch daily calls into the lab's congestion.csv schema.

    transit_gap is computed against a pre-crisis baseline mean. If no baseline
    dates are supplied, use the 365 calendar days ending the day before crisis_start.
    """
    df = raw.copy()
    df["date"] = pd.to_datetime(df["date"]).dt.normalize()
    if count_col not in df.columns:
        raise ValueError(f"PortWatch data missing {count_col!r}; available={list(df.columns)}")

    crisis_ts = pd.Timestamp(crisis_start)
    if baseline_end is None:
        baseline_end_ts = crisis_ts - pd.Timedelta(days=1)
    else:
        baseline_end_ts = pd.Timestamp(baseline_end)
    if baseline_start is None:
        baseline_start_ts = baseline_end_ts - pd.Timedelta(days=365)
    else:
        baseline_start_ts = pd.Timestamp(baseline_start)

    baseline = df.loc[(df["date"] >= baseline_start_ts) & (df["date"] <= baseline_end_ts), count_col]
    if baseline.dropna().empty:
        baseline = df[count_col].dropna()
    baseline_mean = float(baseline.mean()) if not baseline.dropna().empty else np.nan
    if not np.isfinite(baseline_mean) or baseline_mean <= 0:
        baseline_mean = 1.0

    out = pd.DataFrame({"date": df["date"]})
    out["transit_gap"] = ((baseline_mean - pd.to_numeric(df[count_col], errors="coerce")) / baseline_mean).clip(-2, 1)
    # PortWatch has vessel counts and DWT by category. It does not directly give idling / dark AIS.
    out["idling_count"] = 0.0
    out["incident_dummy"] = 0.0
    out["protected_transit_count"] = 0.0
    out["dark_transit_indicator"] = 0.0
    out["peace_sentiment_relief"] = 0.0
    out["war_risk_proxy"] = out["transit_gap"].clip(lower=0)
    out["freight_proxy"] = out["transit_gap"].clip(lower=0)

    # Keep useful audit columns. The feature builder ignores unknown columns, but humans like them.
    for col in ["n_total", "n_tanker", "n_container", "n_dry_bulk", "capacity", "capacity_tanker"]:
        if col in df.columns:
            out[col] = pd.to_numeric(df[col], errors="coerce")
    out["portwatch_baseline_mean"] = baseline_mean
    return out.sort_values("date")


def fetch_yfinance_prices(tickers: Iterable[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Fetch adjusted daily closes using yfinance.

    yfinance is convenient but unofficial. Treat it as a classroom/research source,
    not a regulated market data feed.
    """
    try:
        import yfinance as yf
    except ImportError as exc:
        raise ImportError("Install yfinance or run with --price-provider stooq") from exc

    data = yf.download(list(tickers), start=start, end=end, auto_adjust=True, progress=False, group_by="column")
    if data.empty:
        raise RuntimeError("yfinance returned no price data")
    if isinstance(data.columns, pd.MultiIndex):
        if "Close" in data.columns.get_level_values(0):
            close = data["Close"]
        else:
            close = data.xs("Close", axis=1, level=-1)
    else:
        close = data[["Close"]].rename(columns={"Close": list(tickers)[0]})
    close.index = pd.to_datetime(close.index).tz_localize(None).normalize()
    close = close.sort_index()
    # yfinance drops failed tickers silently sometimes; force requested order where possible.
    return close.reindex(columns=list(tickers)).apply(pd.to_numeric, errors="coerce").ffill()


def fetch_stooq_prices(tickers: Iterable[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Fetch daily closes from Stooq's CSV endpoint.

    Stooq often wants US ETF tickers as e.g. ewj.us. The function tries ticker.us,
    then raw ticker. It is slower than batch yfinance but needs no key.
    """
    out: dict[str, pd.Series] = {}
    d1 = pd.Timestamp(start).strftime("%Y%m%d")
    d2 = pd.Timestamp(end or pd.Timestamp.today()).strftime("%Y%m%d")
    for ticker in tickers:
        candidates = [f"{ticker.lower()}.us", ticker.lower()]
        last_error: Exception | None = None
        for symbol in candidates:
            url = f"https://stooq.com/q/d/l/?s={symbol}&d1={d1}&d2={d2}&i=d"
            try:
                df = pd.read_csv(url)
                if not df.empty and "Date" in df.columns and "Close" in df.columns:
                    s = pd.Series(pd.to_numeric(df["Close"], errors="coerce").values, index=pd.to_datetime(df["Date"]), name=ticker)
                    out[ticker] = s.sort_index()
                    break
            except Exception as exc:  # noqa: BLE001 - keep trying candidates.
                last_error = exc
        if ticker not in out:
            raise RuntimeError(f"Could not fetch Stooq data for {ticker}; last_error={last_error}")
    prices = pd.DataFrame(out).sort_index().ffill()
    prices.index = pd.to_datetime(prices.index).normalize()
    return prices


def fetch_fred_series(series_id: str, api_key: str, start: str, end: str | None = None) -> pd.Series:
    params = {
        "series_id": series_id,
        "api_key": api_key,
        "file_type": "json",
        "observation_start": _to_date_string(start),
    }
    if end:
        params["observation_end"] = _to_date_string(end)
    payload = _request_json(FRED_OBS_URL, params)
    obs = payload.get("observations", [])
    if not obs:
        raise RuntimeError(f"FRED returned no observations for {series_id}")
    df = pd.DataFrame(obs)
    df["date"] = pd.to_datetime(df["date"])
    df["value"] = pd.to_numeric(df["value"].replace(".", np.nan), errors="coerce")
    return df.set_index("date")["value"].sort_index().rename(series_id)


def fetch_oil_from_fred(api_key: str, start: str, end: str | None = None) -> tuple[pd.Series, pd.Series]:
    brent = fetch_fred_series(FRED_OIL_SERIES["brent"], api_key, start, end).rename("brent")
    wti = fetch_fred_series(FRED_OIL_SERIES["wti"], api_key, start, end).rename("wti")
    return brent, wti


def fetch_oil_from_yfinance(start: str, end: str | None = None) -> tuple[pd.Series, pd.Series]:
    oil = fetch_yfinance_prices(["BZ=F", "CL=F"], start=start, end=end)
    return oil["BZ=F"].rename("brent"), oil["CL=F"].rename("wti")


def fetch_worldbank_indicator(countries_iso3: Iterable[str], indicator: str, start_year: int | None = None) -> pd.DataFrame:
    """Fetch World Bank annual indicator data. No key required."""
    countries = ";".join(sorted(set(countries_iso3)))
    url = WORLDBANK_INDICATOR_URL.format(countries=countries, indicator=indicator)
    params = {"format": "json", "per_page": 20000}
    payload = _request_json(url, params)
    if not isinstance(payload, list) or len(payload) < 2:
        raise RuntimeError(f"Unexpected World Bank response for {indicator}: {str(payload)[:300]}")
    rows = payload[1] or []
    records = []
    for r in rows:
        year = pd.to_numeric(r.get("date"), errors="coerce")
        if pd.isna(year):
            continue
        if start_year is not None and int(year) < start_year:
            continue
        records.append(
            {
                "iso3": r.get("countryiso3code"),
                "country": (r.get("country") or {}).get("value"),
                "year": int(year),
                "value": r.get("value"),
                "indicator": indicator,
            }
        )
    out = pd.DataFrame(records)
    if out.empty:
        return pd.DataFrame(columns=["iso3", "country", "year", "value", "indicator"])
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    return out.dropna(subset=["iso3", "year"]).sort_values(["iso3", "year"])


def build_meta_from_defaults(tickers: Iterable[str], enrich_worldbank: bool = True) -> pd.DataFrame:
    """Create a usable meta.csv from ETF tickers and optional World Bank energy-import data.

    The exposure fields are intentionally heuristic. They are not facts about a
    specific barrel flow; they are starting values for sensitivity analysis.
    """
    rows = []
    for t in tickers:
        info = DEFAULT_TICKER_COUNTRY_MAP.get(t, {"country": t, "iso3": "", "role": "neutral"})
        role = info["role"]
        if role == "importer":
            hormuz_share = 0.45
            oil_import_dependence = 0.65
            buffer = 28
            quality = 0.25
        elif role == "exporter":
            hormuz_share = 0.08
            oil_import_dependence = 0.15
            buffer = 35
            quality = 0.08
        else:
            hormuz_share = 0.18
            oil_import_dependence = 0.35
            buffer = 32
            quality = 0.12
        transit_days = {
            "Japan": 18,
            "South Korea": 17,
            "Taiwan": 16,
            "India": 7,
            "Singapore": 10,
            "Germany": 28,
            "United Kingdom": 30,
            "France": 29,
            "Italy": 24,
            "Australia": 26,
            "Canada": 38,
            "Brazil": 34,
            "Mexico": 35,
            "South Africa": 20,
            "Turkey": 14,
        }.get(info["country"], 25)
        rows.append(
            {
                "ticker": t,
                "country": info["country"],
                "iso3": info.get("iso3", ""),
                "role": role,
                "hormuz_share": hormuz_share,
                "oil_import_dependence": oil_import_dependence,
                "transit_days": transit_days,
                "effective_buffer_days": buffer,
                "quality_penalty": quality,
                "meta_note": "heuristic_default",
            }
        )
    meta = pd.DataFrame(rows)

    if enrich_worldbank:
        iso3s = [x for x in meta["iso3"].dropna().unique().tolist() if x]
        try:
            wb = fetch_worldbank_indicator(iso3s, "EG.IMP.CONS.ZS", start_year=2018)
            latest = wb.dropna(subset=["value"]).sort_values("year").groupby("iso3").tail(1)
            latest = latest.set_index("iso3")["value"]
            # Convert net energy imports % of energy use into a bounded stress scalar.
            # Negative values mean net exporter; positive importers get higher dependence.
            for idx, row in meta.iterrows():
                val = latest.get(row["iso3"])
                if pd.notna(val):
                    scalar = float(np.clip(val / 100.0, -0.5, 1.0))
                    if scalar > 0:
                        meta.loc[idx, "oil_import_dependence"] = max(meta.loc[idx, "oil_import_dependence"], scalar)
                    elif scalar < -0.05:
                        meta.loc[idx, "role"] = "exporter" if row["role"] != "importer" else row["role"]
                    meta.loc[idx, "worldbank_energy_imports_pct"] = val
                    meta.loc[idx, "meta_note"] = "heuristic_plus_worldbank_EG.IMP.CONS.ZS"
        except Exception as exc:  # noqa: BLE001 - enrichment is optional.
            meta["worldbank_fetch_error"] = str(exc)[:200]
    return meta


def build_cpi_panel_from_fred(
    tickers: Iterable[str],
    start: str,
    end: str | None,
    api_key: str | None,
    cpi_series_map_csv: str | Path | None = None,
) -> pd.DataFrame:
    """Build release-date-indexed CPI YoY panel.

    If no FRED key is available, return a zero placeholder so the pipeline can
    run while keeping the schema intact. CPI should be considered optional until
    the class decides how to handle release calendars per market.
    """
    tickers = list(tickers)
    if cpi_series_map_csv:
        mapping_df = pd.read_csv(cpi_series_map_csv)
        mapping = dict(zip(mapping_df["ticker"].astype(str), mapping_df["series_id"].astype(str)))
    else:
        mapping = DEFAULT_FRED_CPI_SERIES_BY_TICKER

    if not api_key:
        dates = pd.date_range(start=start, end=end or pd.Timestamp.today(), freq="MS")
        out = pd.DataFrame(0.0, index=dates, columns=tickers)
        out.index.name = "release_date"
        return out

    series = {}
    errors = {}
    for t in tickers:
        sid = mapping.get(t)
        if not sid:
            continue
        try:
            s = fetch_fred_series(sid, api_key=api_key, start=start, end=end)
            yoy = s.pct_change(12) * 100.0 if s.dropna().median() > 20 else s
            series[t] = yoy.rename(t)
        except Exception as exc:  # noqa: BLE001
            errors[t] = str(exc)
    if not series:
        dates = pd.date_range(start=start, end=end or pd.Timestamp.today(), freq="MS")
        out = pd.DataFrame(0.0, index=dates, columns=tickers)
    else:
        out = pd.DataFrame(series).reindex(columns=tickers).sort_index()
        out = out.ffill().fillna(0.0)
    out.index = pd.to_datetime(out.index).normalize()
    out.index.name = "release_date"
    if errors:
        out.attrs["fred_cpi_errors"] = errors
    return out


def fetch_gdelt_timeline_raw(query: str, start: str, end: str | None = None) -> pd.Series:
    """Fetch daily raw article counts from GDELT DOC 2.0 TimelineVolRaw.

    GDELT's DOC API behavior changes over time and the searchable horizon can be
    limited. This function is best treated as an optional weak news-intensity proxy.
    """
    start_dt = pd.Timestamp(start).strftime("%Y%m%d%H%M%S")
    end_dt = pd.Timestamp(end or pd.Timestamp.today()).strftime("%Y%m%d%H%M%S")
    params = {
        "query": query,
        "mode": "timelinevolraw",
        "format": "json",
        "startdatetime": start_dt,
        "enddatetime": end_dt,
    }
    payload = _request_json(GDELT_DOC_URL, params, timeout=90)
    # Common response shape: {"timeline":[{"date":"YYYYMMDDTHHMMSSZ", "value": n}, ...]}
    items = payload.get("timeline") or payload.get("data") or []
    rows = []
    for item in items:
        date_raw = item.get("date") or item.get("datetime") or item.get("time")
        value = item.get("value") or item.get("count") or item.get("norm")
        if date_raw is None:
            continue
        rows.append({"date": pd.to_datetime(str(date_raw).replace("T", " ").replace("Z", ""), errors="coerce"), "value": value})
    if not rows:
        return pd.Series(dtype=float, name="gdelt")
    df = pd.DataFrame(rows).dropna(subset=["date"])
    df["date"] = df["date"].dt.normalize()
    df["value"] = pd.to_numeric(df["value"], errors="coerce").fillna(0.0)
    return df.groupby("date")["value"].sum().sort_index().rename("gdelt")


def add_gdelt_news_proxies(congestion: pd.DataFrame, start: str, end: str | None = None) -> pd.DataFrame:
    """Add weak free-news proxies for incidents and de-escalation from GDELT counts."""
    out = congestion.copy()
    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    idx = pd.DatetimeIndex(out["date"])
    try:
        incident_q = '(("Strait of Hormuz" OR Hormuz) (attack OR missile OR drone OR tanker OR blockade OR closure OR mine OR seized))'
        peace_q = '(("Strait of Hormuz" OR Hormuz) (ceasefire OR talks OR deal OR diplomacy OR de-escalation OR reopened))'
        incident = fetch_gdelt_timeline_raw(incident_q, start=start, end=end).reindex(idx, fill_value=0.0)
        peace = fetch_gdelt_timeline_raw(peace_q, start=start, end=end).reindex(idx, fill_value=0.0)
        inc_z = (incident - incident.rolling(14, min_periods=3).mean()) / incident.rolling(14, min_periods=3).std(ddof=0).replace(0, np.nan)
        peace_z = (peace - peace.rolling(14, min_periods=3).mean()) / peace.rolling(14, min_periods=3).std(ddof=0).replace(0, np.nan)
        out["incident_dummy"] = (inc_z.fillna(0.0) > 1.5).astype(float).values
        out["peace_sentiment_relief"] = peace_z.clip(lower=0).fillna(0.0).values
        out["gdelt_incident_count"] = incident.values
        out["gdelt_peace_count"] = peace.values
    except Exception as exc:  # noqa: BLE001
        out["gdelt_fetch_error"] = str(exc)[:200]
    return out


def write_lab_csvs(
    output_dir: str | Path,
    prices: pd.DataFrame,
    brent: pd.Series,
    wti: pd.Series,
    congestion: pd.DataFrame,
    meta: pd.DataFrame,
    cpi_yoy: pd.DataFrame,
    spread_bps_default: float = 8.0,
    borrow_bps_default: float = 0.0,
) -> None:
    """Write all CSVs required by ``load_bundle_from_csv_dir``."""
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    tickers = meta["ticker"].astype(str).tolist()
    prices = prices.reindex(columns=tickers).sort_index().ffill().dropna(how="all")
    prices.index.name = "date"
    prices.to_csv(root / "prices_local.csv")

    fx = pd.DataFrame(1.0, index=prices.index, columns=tickers)
    fx.index.name = "date"
    fx.to_csv(root / "fx_usd_per_local.csv")

    spread = pd.DataFrame(float(spread_bps_default), index=prices.index, columns=tickers)
    spread.index.name = "date"
    spread.to_csv(root / "spread_bps.csv")

    borrow = pd.DataFrame(float(borrow_bps_default), index=prices.index, columns=tickers)
    borrow.index.name = "date"
    borrow.to_csv(root / "borrow_bps.csv")

    brent = brent.sort_index().reindex(prices.index).ffill().rename("brent")
    brent.index.name = "date"
    brent.to_csv(root / "brent.csv")

    wti = wti.sort_index().reindex(prices.index).ffill().rename("wti")
    wti.index.name = "date"
    wti.to_csv(root / "wti.csv")

    cpi_yoy = cpi_yoy.reindex(columns=tickers).sort_index().ffill().fillna(0.0)
    cpi_yoy.index.name = "release_date"
    cpi_yoy.to_csv(root / "cpi_yoy.csv")

    congestion = congestion.copy()
    congestion["date"] = pd.to_datetime(congestion["date"]).dt.normalize()
    congestion = congestion.drop_duplicates("date").sort_values("date")
    # Align/fill to trading dates so DataBundle alignment doesn't shrink unexpectedly.
    congestion = congestion.set_index("date").reindex(prices.index).ffill().fillna(0.0).reset_index(names="date")
    congestion.to_csv(root / "congestion.csv", index=False)

    # The lab validator ignores extra columns like iso3/meta_note.
    meta.to_csv(root / "meta.csv", index=False)

    benchmark = prices.mean(axis=1).rename("benchmark")
    benchmark.index.name = "date"
    benchmark.to_csv(root / "benchmark.csv")


def build_dataset(config: SourceConfig, output_dir: str | Path) -> dict[str, str]:
    """Fetch a first-pass free/low-friction dataset and write lab-ready CSVs."""
    fred_key = config.fred_api_key or os.environ.get("FRED_API_KEY")
    end = config.end or pd.Timestamp.today().strftime("%Y-%m-%d")
    tickers = list(config.tickers)

    if config.price_provider.lower() == "stooq":
        prices = fetch_stooq_prices(tickers, start=config.start, end=end)
        price_source = "Stooq CSV"
    else:
        prices = fetch_yfinance_prices(tickers, start=config.start, end=end)
        price_source = "yfinance/Yahoo public endpoints"

    try:
        if fred_key:
            brent, wti = fetch_oil_from_fred(fred_key, start=config.start, end=end)
            oil_source = "FRED daily EIA-origin crude spot series"
        else:
            brent, wti = fetch_oil_from_yfinance(start=config.start, end=end)
            oil_source = "yfinance futures proxies BZ=F, CL=F"
    except Exception:
        # Last fallback: use oil futures proxies if FRED fails.
        brent, wti = fetch_oil_from_yfinance(start=config.start, end=end)
        oil_source = "yfinance futures proxies BZ=F, CL=F after FRED fallback"

    raw_portwatch = fetch_portwatch_daily_chokepoint(
        portid=config.portwatch_portid,
        start=config.start,
        end=end,
        sleep_s=config.sleep_s,
    )
    congestion = portwatch_to_congestion(
        raw_portwatch,
        crisis_start=config.crisis_start,
        baseline_start=config.baseline_start,
        baseline_end=config.baseline_end,
    )
    if config.gdelt_enabled:
        congestion = add_gdelt_news_proxies(congestion, start=config.start, end=end)

    meta = build_meta_from_defaults(tickers, enrich_worldbank=True)
    cpi = build_cpi_panel_from_fred(tickers, start=config.start, end=end, api_key=fred_key)
    write_lab_csvs(output_dir, prices=prices, brent=brent, wti=wti, congestion=congestion, meta=meta, cpi_yoy=cpi)

    manifest = {
        "created_at": pd.Timestamp.utcnow().isoformat(),
        "start": config.start,
        "end": end,
        "crisis_start": config.crisis_start,
        "tickers": ",".join(tickers),
        "price_source": price_source,
        "oil_source": oil_source,
        "portwatch_source": "IMF PortWatch ArcGIS FeatureServer Daily_Chokepoints_Data",
        "meta_source": "heuristics plus optional World Bank EG.IMP.CONS.ZS enrichment",
        "cpi_source": "FRED CPI map if FRED_API_KEY supplied; otherwise zero placeholder",
        "gdelt_source": "GDELT DOC 2.0 TimelineVolRaw news-count proxy" if config.gdelt_enabled else "disabled",
    }
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(output_dir) / "data_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    raw_dir = Path(output_dir) / "raw"
    raw_dir.mkdir(exist_ok=True)
    raw_portwatch.to_csv(raw_dir / "portwatch_daily_chokepoint_raw.csv", index=False)
    return manifest
