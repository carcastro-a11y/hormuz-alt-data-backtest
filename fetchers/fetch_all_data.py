"""
Fetch BOTH:
  1. The 10 country ETFs + Brent/WTI/SPY through May 15, 2026
  2. The 100-ticker stock-level sleeve universe (Petrobras vs Itau, Woodside vs
     Woolworths, etc) with FX conversion

Run this on YOUR machine (Yahoo is firewalled from Claude's sandbox).

Requirements:
    pip install yfinance pandas

Usage (from inside the hormuz_strategy_lab folder):
    python fetch_all_data.py --base-dir data_sourced \\
        --etf-out data_extended \\
        --sleeve-out data_sleeves \\
        --universe starter_country_sleeves.csv

Then zip BOTH data_extended/ and data_sleeves/ and send back to Claude.

starter_country_sleeves.csv comes from the logic-guided dossier zip
(hormuz_logic_guided_dossier/v2_dependencies/). Copy it next to this script.
"""
import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

ETF_TICKERS = ['EWJ', 'EWY', 'INDA', 'EWG', 'EWC', 'EWZ', 'EWA', 'EWT', 'EWS', 'EWU']
START = '2025-01-01'
END = '2026-05-16'  # exclusive in yfinance


def _close(tickers, start, end):
    data = yf.download(tickers, start=start, end=end, auto_adjust=True,
                       progress=False, group_by='ticker', threads=True)
    if isinstance(data.columns, pd.MultiIndex):
        out = {}
        for t in tickers:
            if (t, 'Close') in data.columns:
                out[t] = data[(t, 'Close')]
            elif (t, 'Adj Close') in data.columns:
                out[t] = data[(t, 'Adj Close')]
        return pd.DataFrame(out).sort_index()
    return data[['Close']].rename(columns={'Close': tickers[0]}).sort_index()


# ------------- PART 1: ETF refresh -------------

def refresh_etfs(base_dir: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n=== PART 1: Refreshing 10 ETFs + Brent/WTI/SPY through {END} ===')

    prices = _close(ETF_TICKERS, START, END)
    prices.index.name = 'date'
    prices = prices.dropna(how='all')
    print(f'  prices_local: {prices.shape}, latest = {prices.index.max().date()}')
    prices.to_csv(out_dir / 'prices_local.csv')

    fx = pd.DataFrame(1.0, index=prices.index, columns=ETF_TICKERS)
    fx.to_csv(out_dir / 'fx_usd_per_local.csv')

    brent = _close(['BZ=F'], START, END).rename(columns={'BZ=F': 'brent'})
    brent.index.name = 'date'
    brent.to_csv(out_dir / 'brent.csv')
    print(f'  brent: {brent.shape}, latest = {brent.index.max().date()}')

    wti = _close(['CL=F'], START, END).rename(columns={'CL=F': 'wti'})
    wti.index.name = 'date'
    wti.to_csv(out_dir / 'wti.csv')
    print(f'  wti: {wti.shape}, latest = {wti.index.max().date()}')

    spy = _close(['SPY'], START, END).rename(columns={'SPY': 'benchmark'})
    spy.index.name = 'date'
    spy.to_csv(out_dir / 'benchmark.csv')

    for fname in ['congestion.csv', 'meta.csv', 'cpi_yoy.csv', 'spread_bps.csv',
                  'borrow_bps.csv', 'data_manifest.json']:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
            print(f'  copied {fname}')


# ------------- PART 2: Sleeve universe -------------

def build_sleeve_universe(base_dir: Path, out_dir: Path, universe_csv: Path):
    if not universe_csv.exists():
        print(f'\n=== PART 2 SKIPPED: {universe_csv} not found ===')
        print('  To run sleeve build: copy starter_country_sleeves.csv from')
        print('  hormuz_logic_guided_dossier/v2_dependencies/ next to this script.')
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n=== PART 2: Building sleeve universe from {universe_csv.name} ===')

    universe = pd.read_csv(universe_csv)
    tickers = universe['yahoo_ticker'].tolist()
    print(f'  Attempting to pull {len(tickers)} stock-level tickers...')

    # Pull in batches to be kinder to Yahoo
    BATCH = 25
    frames = []
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i+BATCH]
        print(f'  batch {i//BATCH + 1}: {batch[0]}..{batch[-1]} ({len(batch)} tickers)')
        df = _close(batch, START, END)
        frames.append(df)
    prices_local_raw = pd.concat(frames, axis=1).sort_index()

    # Drop tickers with too few obs
    min_obs = int(0.7 * len(prices_local_raw))
    keep = [t for t in prices_local_raw.columns if prices_local_raw[t].notna().sum() >= min_obs]
    dropped = [t for t in tickers if t not in keep]
    if dropped:
        print(f'  dropping {len(dropped)} sparse tickers: {dropped[:10]}{"..." if len(dropped)>10 else ""}')

    prices_local = prices_local_raw[keep].copy()
    prices_local.index.name = 'date'
    prices_local = prices_local.ffill(limit=3).dropna(how='all')
    print(f'  prices_local: {prices_local.shape}, latest = {prices_local.index.max().date()}')

    # Build FX panel: USD per local currency
    universe_kept = universe[universe['yahoo_ticker'].isin(keep)].copy()
    fx_symbols = universe_kept[['yahoo_ticker', 'fx_yahoo', 'fx_inverse']].drop_duplicates()
    unique_fx = fx_symbols['fx_yahoo'].dropna().unique().tolist()
    unique_fx = [x for x in unique_fx if x and x != 'nan']
    print(f'  pulling {len(unique_fx)} FX series...')
    fx_raw = _close(unique_fx, START, END) if unique_fx else pd.DataFrame()

    fx_panel = pd.DataFrame(1.0, index=prices_local.index, columns=keep)
    for _, row in fx_symbols.iterrows():
        t = row['yahoo_ticker']
        sym = row['fx_yahoo']
        invert = bool(row['fx_inverse']) if pd.notna(row['fx_inverse']) else False
        if sym in fx_raw.columns:
            series = fx_raw[sym].reindex(prices_local.index).ffill()
            if invert:
                series = 1.0 / series.replace(0, np.nan)
            fx_panel[t] = series
    fx_panel = fx_panel.ffill().bfill().fillna(1.0)
    fx_panel.to_csv(out_dir / 'fx_usd_per_local.csv')
    prices_local.to_csv(out_dir / 'prices_local.csv')

    # Meta: derive from universe with country-level Hormuz/oil-import metadata
    # Pull country-level metadata from existing meta.csv where possible
    base_meta = pd.read_csv(base_dir / 'meta.csv') if (base_dir / 'meta.csv').exists() else pd.DataFrame()
    country_lookup = {}
    if not base_meta.empty:
        for _, r in base_meta.iterrows():
            country_lookup[r['country']] = r

    meta_rows = []
    for _, r in universe_kept.iterrows():
        country = r['country']
        country_meta = country_lookup.get(country, {})
        meta_rows.append({
            'ticker': r['yahoo_ticker'],
            'country': country,
            'iso3': country_meta.get('iso3', ''),
            'role': 'exporter' if r['oil_beta'] > 0.5 else ('importer' if r['oil_beta'] < -0.2 else 'neutral'),
            'sleeve': r['sleeve'],
            'crisis_beta_sign': r['crisis_beta_sign'],
            'oil_beta': r['oil_beta'],
            'hormuz_share': country_meta.get('hormuz_share', 0.45),
            'oil_import_dependence': country_meta.get('oil_import_dependence', 0.65),
            'transit_days': country_meta.get('transit_days', 18),
            'effective_buffer_days': country_meta.get('effective_buffer_days', 28),
            'quality_penalty': country_meta.get('quality_penalty', 0.25),
            'name': r['name'],
        })
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(out_dir / 'meta.csv', index=False)
    print(f'  meta: {meta.shape}, {meta["country"].nunique()} countries, {meta["sleeve"].value_counts().to_dict()}')

    # Spread/borrow defaults — stock-level we don't have, so use heuristic placeholders
    spread = pd.DataFrame(15.0, index=prices_local.index, columns=keep)  # 15 bps default
    spread.to_csv(out_dir / 'spread_bps.csv')
    borrow = pd.DataFrame(100.0, index=prices_local.index, columns=keep)  # 100 bps default
    borrow.to_csv(out_dir / 'borrow_bps.csv')

    # CPI: broadcast country-level CPI to each ticker in that country
    if (base_dir / 'cpi_yoy.csv').exists():
        cpi_etf = pd.read_csv(base_dir / 'cpi_yoy.csv')
        date_col = cpi_etf.columns[0]
        cpi_etf[date_col] = pd.to_datetime(cpi_etf[date_col])
        cpi_etf = cpi_etf.set_index(date_col)
        # Map ETF -> country, then country -> stocks
        etf_country = base_meta.set_index('ticker')['country'].to_dict() if not base_meta.empty else {}
        country_to_etf = {v: k for k, v in etf_country.items()}
        out_cpi = pd.DataFrame(index=cpi_etf.index)
        for stock_ticker in keep:
            country = universe_kept[universe_kept['yahoo_ticker'] == stock_ticker]['country'].iloc[0]
            etf = country_to_etf.get(country)
            if etf and etf in cpi_etf.columns:
                out_cpi[stock_ticker] = cpi_etf[etf]
            else:
                out_cpi[stock_ticker] = 0.0
        out_cpi.index.name = 'release_date'
        out_cpi.to_csv(out_dir / 'cpi_yoy.csv')

    # Brent/WTI/congestion/benchmark — copy through from the extended ETF folder
    # (will be filled in by the runner from the extended folder)
    for fname in ['brent.csv', 'wti.csv', 'congestion.csv', 'benchmark.csv']:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)
    print(f'  Done. Sleeve universe folder: {out_dir.resolve()}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-dir', required=True, help='Existing data_sourced folder with PortWatch+meta')
    ap.add_argument('--etf-out', default='data_extended', help='Output folder for refreshed 10 ETFs')
    ap.add_argument('--sleeve-out', default='data_sleeves', help='Output folder for 100-stock sleeves')
    ap.add_argument('--universe', default='starter_country_sleeves.csv', help='Sleeve universe CSV')
    args = ap.parse_args()

    base = Path(args.base_dir)
    etf_out = Path(args.etf_out)
    sleeve_out = Path(args.sleeve_out)
    universe = Path(args.universe)

    refresh_etfs(base, etf_out)

    # After ETFs are refreshed, point the sleeve build at the EXTENDED folder
    # so brent/wti/congestion are the latest
    build_sleeve_universe(etf_out, sleeve_out, universe)

    print('\n=== DONE ===')
    print(f'Send back BOTH folders:')
    print(f'  {etf_out.resolve()}')
    print(f'  {sleeve_out.resolve()}')


if __name__ == '__main__':
    main()
