from __future__ import annotations

import argparse
import os

from hormuz_lab.sources import SourceConfig, build_dataset


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Source lab-ready CSV data for the Hormuz Strategy Lab.")
    p.add_argument("--out-dir", default="data_sourced", help="Directory to write prices/meta/congestion/etc CSVs.")
    p.add_argument("--start", default="2025-01-01", help="Start date, YYYY-MM-DD.")
    p.add_argument("--end", default=None, help="End date, YYYY-MM-DD. Defaults to today.")
    p.add_argument("--crisis-start", default="2026-02-28", help="Shock/closure start date for baseline transit gap.")
    p.add_argument("--baseline-start", default=None, help="Optional baseline start for PortWatch transit gap.")
    p.add_argument("--baseline-end", default=None, help="Optional baseline end for PortWatch transit gap.")
    p.add_argument("--portwatch-portid", default="chokepoint14", help="PortWatch chokepoint id. Default is Hormuz.")
    p.add_argument("--price-provider", default="yfinance", choices=["yfinance", "stooq"], help="ETF price source.")
    p.add_argument(
        "--tickers",
        nargs="+",
        default=["EWJ", "EWY", "INDA", "EWG", "EWC", "EWZ", "EWA", "EWT", "EWS", "EWU"],
        help="Country ETF tickers to include.",
    )
    p.add_argument("--fred-api-key", default=os.environ.get("FRED_API_KEY"), help="Optional FRED API key. Can also use env FRED_API_KEY.")
    p.add_argument("--no-gdelt", action="store_true", help="Disable GDELT news proxy pulls.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = SourceConfig(
        start=args.start,
        end=args.end,
        crisis_start=args.crisis_start,
        baseline_start=args.baseline_start,
        baseline_end=args.baseline_end,
        portwatch_portid=args.portwatch_portid,
        price_provider=args.price_provider,
        tickers=tuple(args.tickers),
        fred_api_key=args.fred_api_key,
        gdelt_enabled=not args.no_gdelt,
    )
    manifest = build_dataset(cfg, args.out_dir)
    print("Wrote sourced dataset to", args.out_dir)
    for k, v in manifest.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
