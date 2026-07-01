from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


@dataclass
class DataBundle:
    """All data needed by the Hormuz strategy lab.

    Most matrices are wide DataFrames indexed by date, with one column per
    tradable asset/country ETF. Use 1.0 FX values for USD-quoted ETFs.
    """

    prices_local: pd.DataFrame
    fx_usd_per_local: pd.DataFrame
    cpi_yoy: pd.DataFrame
    meta: pd.DataFrame
    brent: pd.Series
    wti: pd.Series
    congestion: pd.DataFrame
    spread_bps: pd.DataFrame
    borrow_bps: pd.DataFrame | None = None
    benchmark: pd.Series | None = None

    def assets(self) -> list[str]:
        return self.meta["ticker"].astype(str).tolist()

    def aligned(self) -> "DataBundle":
        """Return a copy aligned to common trading dates and asset order."""
        assets = self.assets()
        idx = self.prices_local.index
        idx = idx.intersection(self.fx_usd_per_local.index)
        idx = idx.intersection(self.spread_bps.index)
        idx = idx.intersection(self.brent.index)
        idx = idx.intersection(self.wti.index)
        idx = idx.intersection(self.congestion.index)
        idx = idx.sort_values()

        borrow = None
        if self.borrow_bps is not None:
            borrow = self.borrow_bps.reindex(idx).ffill()[assets]

        benchmark = None
        if self.benchmark is not None:
            benchmark = self.benchmark.reindex(idx).ffill()

        return DataBundle(
            prices_local=self.prices_local.reindex(idx).ffill()[assets],
            fx_usd_per_local=self.fx_usd_per_local.reindex(idx).ffill()[assets],
            cpi_yoy=self.cpi_yoy.sort_index()[assets],
            meta=self.meta.copy(),
            brent=self.brent.reindex(idx).ffill().rename("brent"),
            wti=self.wti.reindex(idx).ffill().rename("wti"),
            congestion=self.congestion.reindex(idx).ffill(),
            spread_bps=self.spread_bps.reindex(idx).ffill()[assets],
            borrow_bps=borrow,
            benchmark=benchmark,
        )


def _read_wide_csv(path: Path, date_col: str = "date") -> pd.DataFrame:
    df = pd.read_csv(path)
    if date_col not in df.columns:
        # allow release_date for CPI
        date_candidates = [c for c in df.columns if "date" in c.lower()]
        if not date_candidates:
            raise ValueError(f"{path.name} needs a date/release_date column")
        date_col = date_candidates[0]
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.set_index(date_col).sort_index()
    return df.apply(pd.to_numeric, errors="coerce")


def _read_series_csv(path: Path, value_name: str) -> pd.Series:
    df = _read_wide_csv(path)
    if value_name in df.columns:
        return df[value_name].rename(value_name)
    if df.shape[1] == 1:
        return df.iloc[:, 0].rename(value_name)
    raise ValueError(f"{path.name} needs a single value column or a column named {value_name!r}")


def load_bundle_from_csv_dir(input_dir: str | Path) -> DataBundle:
    """Load a DataBundle from a folder using the schema in the project README.

    Expected files:
        prices_local.csv, fx_usd_per_local.csv, cpi_yoy.csv, meta.csv,
        brent.csv, wti.csv, congestion.csv, spread_bps.csv

    Optional:
        borrow_bps.csv, benchmark.csv
    """
    root = Path(input_dir)
    prices = _read_wide_csv(root / "prices_local.csv")
    fx = _read_wide_csv(root / "fx_usd_per_local.csv")
    cpi = _read_wide_csv(root / "cpi_yoy.csv")
    meta = pd.read_csv(root / "meta.csv")
    brent = _read_series_csv(root / "brent.csv", "brent")
    wti = _read_series_csv(root / "wti.csv", "wti")
    congestion = _read_wide_csv(root / "congestion.csv")
    spreads = _read_wide_csv(root / "spread_bps.csv")

    borrow = None
    if (root / "borrow_bps.csv").exists():
        borrow = _read_wide_csv(root / "borrow_bps.csv")

    benchmark = None
    if (root / "benchmark.csv").exists():
        benchmark = _read_series_csv(root / "benchmark.csv", "benchmark")

    bundle = DataBundle(prices, fx, cpi, meta, brent, wti, congestion, spreads, borrow, benchmark)
    validate_bundle(bundle)
    return bundle.aligned()


def validate_bundle(bundle: DataBundle) -> None:
    """Fail loudly if the data are not shaped like the strategy expects."""
    required_meta = {
        "ticker",
        "country",
        "role",
        "hormuz_share",
        "oil_import_dependence",
        "transit_days",
        "effective_buffer_days",
        "quality_penalty",
    }
    missing_meta = required_meta - set(bundle.meta.columns)
    if missing_meta:
        raise ValueError(f"meta.csv missing required columns: {sorted(missing_meta)}")

    assets = bundle.assets()
    frames = {
        "prices_local": bundle.prices_local,
        "fx_usd_per_local": bundle.fx_usd_per_local,
        "cpi_yoy": bundle.cpi_yoy,
        "spread_bps": bundle.spread_bps,
    }
    if bundle.borrow_bps is not None:
        frames["borrow_bps"] = bundle.borrow_bps
    for name, df in frames.items():
        missing = [a for a in assets if a not in df.columns]
        if missing:
            raise ValueError(f"{name} missing asset columns: {missing}")

    if not isinstance(bundle.prices_local.index, pd.DatetimeIndex):
        raise ValueError("prices_local must be indexed by DatetimeIndex")
    if bundle.prices_local.index.has_duplicates:
        raise ValueError("prices_local index has duplicate dates")


def compute_usd_returns(local_prices: pd.DataFrame, fx_usd_per_local: pd.DataFrame) -> pd.DataFrame:
    """Convert local asset and FX moves into USD-denominated daily returns."""
    local_ret = local_prices.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    fx_ret = fx_usd_per_local.pct_change().replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return (1.0 + local_ret) * (1.0 + fx_ret) - 1.0


def monthly_to_daily(monthly_df: pd.DataFrame, daily_index: pd.DatetimeIndex) -> pd.DataFrame:
    """Forward-fill release-date-indexed monthly data onto daily trading dates."""
    out = monthly_df.copy()
    out.index = pd.to_datetime(out.index)
    return out.sort_index().reindex(daily_index, method="ffill")


def slice_bundle(bundle: DataBundle, start: str | None = None, end: str | None = None) -> DataBundle:
    """Convenience date slicing for all daily series. CPI stays release-date indexed."""
    b = bundle.aligned()
    daily_slice = slice(start, end)
    borrow = b.borrow_bps.loc[daily_slice] if b.borrow_bps is not None else None
    benchmark = b.benchmark.loc[daily_slice] if b.benchmark is not None else None
    return DataBundle(
        prices_local=b.prices_local.loc[daily_slice],
        fx_usd_per_local=b.fx_usd_per_local.loc[daily_slice],
        cpi_yoy=b.cpi_yoy.loc[:end] if end else b.cpi_yoy,
        meta=b.meta.copy(),
        brent=b.brent.loc[daily_slice],
        wti=b.wti.loc[daily_slice],
        congestion=b.congestion.loc[daily_slice],
        spread_bps=b.spread_bps.loc[daily_slice],
        borrow_bps=borrow,
        benchmark=benchmark,
    )
