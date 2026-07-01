from __future__ import annotations

"""
Build an expanded stock-level Hormuz data folder from a country-sleeve ticker universe.

This script expects you already have a v1 source_data.py output folder such as data_sourced.
It reuses brent.csv, wti.csv, congestion.csv, benchmark.csv, and country-level exposure
metadata, then downloads local stock prices/FX from Yahoo via yfinance.

Example:
python build_sleeve_universe_data.py \
  --base-dir data_sourced \
  --universe starter_country_sleeves.csv \
  --out-dir data_sleeves \
  --start 2025-01-01 \
  --end 2026-05-06
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def _import_yfinance():
    try:
        import yfinance as yf  # type: ignore
    except ImportError as exc:
        raise SystemExit("Install yfinance first: pip install yfinance") from exc
    return yf


def _download_close(tickers: list[str], start: str, end: str, auto_adjust: bool = True) -> pd.DataFrame:
    yf = _import_yfinance()
    data = yf.download(
        tickers=tickers,
        start=start,
        end=end,
        auto_adjust=auto_adjust,
        progress=False,
        group_by="ticker",
        threads=True,
    )
    if data.empty:
        return pd.DataFrame()
    if isinstance(data.columns, pd.MultiIndex):
        closes = {}
        for t in tickers:
            if (t, "Close") in data.columns:
                closes[t] = data[(t, "Close")]
            elif (t, "Adj Close") in data.columns:
                closes[t] = data[(t, "Adj Close")]
        return pd.DataFrame(closes).sort_index()
    # Single ticker case.
    col = "Close" if "Close" in data.columns else "Adj Close"
    return data[[col]].rename(columns={col: tickers[0]}).sort_index()


def _download_fx(universe: pd.DataFrame, index: pd.DatetimeIndex, start: str, end: str) -> pd.DataFrame:
    # One FX series per ticker, converted into USD per one local currency unit.
    fx = pd.DataFrame(index=index)
    fx_map = universe[["ticker", "fx_yahoo", "fx_inverse"]].drop_duplicates()
    needed = [x for x in fx_map["fx_yahoo"].dropna().astype(str).unique().tolist() if x and x.lower() != "nan"]
    raw = _download_close(needed, start, end) if needed else pd.DataFrame(index=index)
    raw = raw.reindex(index).ffill()
    for _, row in fx_map.iterrows():
        ticker = row["ticker"]
        fx_ticker = str(row.get("fx_yahoo", ""))
        inv = bool(int(row.get("fx_inverse", 0))) if not pd.isna(row.get("fx_inverse", 0)) else False
        if fx_ticker in raw.columns:
            s = raw[fx_ticker].astype(float)
            if inv:
                s = 1.0 / s.replace(0, np.nan)
            fx[ticker] = s
        else:
            # Last-resort fallback: assume USD quoted. Coverage report will flag it.
            fx[ticker] = 1.0
    return fx.ffill().bfill().fillna(1.0)


def _wide_read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    date_col = "date" if "date" in df.columns else df.columns[0]
    df[date_col] = pd.to_datetime(df[date_col])
    return df.set_index(date_col).sort_index()


def _series_read(path: Path) -> pd.Series:
    df = _wide_read(path)
    return df.iloc[:, 0]


def _write_wide(df: pd.DataFrame, path: Path) -> None:
    out = df.copy()
    out.index.name = "date"
    out.reset_index().to_csv(path, index=False)


def _write_series(s: pd.Series, path: Path, name: str) -> None:
    out = s.rename(name).to_frame()
    out.index.name = "date"
    out.reset_index().to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build expanded country-sleeve equity universe data from yfinance.")
    ap.add_argument("--base-dir", type=str, required=True, help="Existing data_sourced folder from source_data.py")
    ap.add_argument("--universe", type=str, default="starter_country_sleeves.csv")
    ap.add_argument("--out-dir", type=str, default="data_sleeves")
    ap.add_argument("--start", type=str, default="2025-01-01")
    ap.add_argument("--end", type=str, default="2026-05-07", help="Yahoo end date is usually exclusive; use tomorrow if needed.")
    ap.add_argument("--min-coverage", type=float, default=0.70)
    args = ap.parse_args()

    base = Path(args.base_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    universe = pd.read_csv(args.universe)
    for col in ["country", "ticker", "yahoo_ticker", "sleeve", "crisis_beta_sign", "oil_beta", "fx_yahoo", "fx_inverse"]:
        if col not in universe.columns:
            raise SystemExit(f"Universe file missing column: {col}")

    print(f"Downloading {len(universe)} tickers from Yahoo...")
    prices_yahoo = _download_close(universe["yahoo_ticker"].astype(str).tolist(), args.start, args.end)
    rename = dict(zip(universe["yahoo_ticker"].astype(str), universe["ticker"].astype(str)))
    prices = prices_yahoo.rename(columns=rename)
    coverage = prices.notna().mean().rename("price_coverage").to_frame()
    keep = coverage.index[coverage["price_coverage"] >= args.min_coverage].tolist()
    dropped = [x for x in universe["ticker"].astype(str).tolist() if x not in keep]
    if dropped:
        print("Dropping sparse/missing tickers:", ", ".join(dropped[:30]), "..." if len(dropped) > 30 else "")
    prices = prices[keep].ffill().dropna(how="all")
    prices = prices.ffill().bfill()
    universe = universe[universe["ticker"].astype(str).isin(keep)].copy()
    universe["ticker"] = universe["ticker"].astype(str)

    print("Downloading FX series...")
    fx = _download_fx(universe, prices.index, args.start, args.end)
    fx = fx[universe["ticker"].tolist()].reindex(prices.index).ffill().bfill().fillna(1.0)

    # Build metadata by inheriting country-level exposure values from the base meta.
    base_meta = pd.read_csv(base / "meta.csv") if (base / "meta.csv").exists() else pd.DataFrame()
    inherited = []
    for _, row in universe.iterrows():
        country = row["country"]
        match = base_meta[base_meta.get("country", pd.Series(dtype=str)).astype(str).eq(str(country))] if not base_meta.empty else pd.DataFrame()
        if len(match):
            src = match.iloc[0].to_dict()
        else:
            src = {}
        role = src.get("role", "importer")
        # Let crisis_beta_sign drive stock-level benefit/harm, while role remains country-level for legacy feature compatibility.
        inherited.append(
            {
                "ticker": row["ticker"],
                "country": country,
                "role": role,
                "hormuz_share": float(src.get("hormuz_share", 0.30)),
                "oil_import_dependence": float(src.get("oil_import_dependence", 0.70)),
                "transit_days": float(src.get("transit_days", 15.0)),
                "effective_buffer_days": float(src.get("effective_buffer_days", 20.0)),
                "quality_penalty": float(src.get("quality_penalty", 0.2)),
                "sleeve": row["sleeve"],
                "crisis_beta_sign": float(row["crisis_beta_sign"]),
                "oil_beta": float(row["oil_beta"]),
                "local_currency": row.get("local_currency", ""),
                "name": row.get("name", row["ticker"]),
                "notes": row.get("notes", ""),
            }
        )
    meta = pd.DataFrame(inherited)

    # CPI: clone country-level CPI from base if possible; otherwise zeros.
    if (base / "cpi_yoy.csv").exists() and not base_meta.empty:
        base_cpi = _wide_read(base / "cpi_yoy.csv")
        cpi = pd.DataFrame(index=base_cpi.index)
        for _, row in meta.iterrows():
            country = row["country"]
            match = base_meta[base_meta["country"].astype(str).eq(str(country))]
            src_ticker = match.iloc[0]["ticker"] if len(match) and match.iloc[0]["ticker"] in base_cpi.columns else None
            cpi[row["ticker"]] = base_cpi[src_ticker] if src_ticker else 0.0
    else:
        cpi = pd.DataFrame(0.0, index=prices.index, columns=meta["ticker"])

    # Spreads/borrow: local names are less frictionless than liquid ETFs; use conservative defaults.
    spread = pd.DataFrame(25.0, index=prices.index, columns=meta["ticker"])
    borrow = pd.DataFrame(75.0, index=prices.index, columns=meta["ticker"])

    # Copy or create global series.
    for filename in ["brent.csv", "wti.csv", "congestion.csv", "benchmark.csv"]:
        src = base / filename
        if src.exists():
            shutil.copy(src, out / filename)
    if not (out / "brent.csv").exists():
        # Emergency fallback from yfinance futures.
        brent = _download_close(["BZ=F"], args.start, args.end).iloc[:, 0].reindex(prices.index).ffill()
        _write_series(brent, out / "brent.csv", "brent")
    if not (out / "wti.csv").exists():
        wti = _download_close(["CL=F"], args.start, args.end).iloc[:, 0].reindex(prices.index).ffill()
        _write_series(wti, out / "wti.csv", "wti")
    if not (out / "congestion.csv").exists():
        cong = pd.DataFrame(index=prices.index, data={
            "transit_gap": 0.0,
            "idling_count": 0.0,
            "incident_dummy": 0.0,
            "protected_transit_count": 0.0,
            "dark_transit_indicator": 0.0,
            "peace_sentiment_relief": 0.0,
            "war_risk_proxy": 0.0,
            "freight_proxy": 0.0,
        })
        _write_wide(cong, out / "congestion.csv")
    if not (out / "benchmark.csv").exists():
        bench = _download_close(["ACWI"], args.start, args.end).iloc[:, 0].reindex(prices.index).ffill()
        _write_series(bench, out / "benchmark.csv", "benchmark")

    _write_wide(prices[meta["ticker"].tolist()], out / "prices_local.csv")
    _write_wide(fx[meta["ticker"].tolist()], out / "fx_usd_per_local.csv")
    _write_wide(cpi[meta["ticker"].tolist()], out / "cpi_yoy.csv")
    _write_wide(spread[meta["ticker"].tolist()], out / "spread_bps.csv")
    _write_wide(borrow[meta["ticker"].tolist()], out / "borrow_bps.csv")
    meta.to_csv(out / "meta.csv", index=False)

    report = meta[["country", "sleeve", "ticker", "name", "crisis_beta_sign", "oil_beta", "notes"]].merge(
        coverage.reset_index().rename(columns={"index": "ticker"}), on="ticker", how="left"
    )
    report.to_csv(out / "coverage_report.csv", index=False)
    counts = report.groupby(["country", "sleeve"])["ticker"].count().unstack(fill_value=0)
    counts.to_csv(out / "country_sleeve_counts.csv")
    print("Wrote", out.resolve())
    print(counts.to_string())
    print("Inspect coverage_report.csv before trusting this universe. It is a starter scaffold, not divine ticker scripture.")


if __name__ == "__main__":
    main()
