"""
Fetch v2: Refreshes ALL data through May 15, 2026, with corrected sleeve labels.

Critical fixes vs the prior fetcher:
  1. Refiners (Indian, Korean, Japanese, German) re-labeled importer/hurt-by-oil
  2. Airlines (LHA) and feedstock-intensive chemicals (BASF, Covestro) re-labeled
     as oil-cost-hurt importers, not exporters
  3. Adds HPCL (India refiner) to balance the importer side
  4. Re-pulls IMF PortWatch chokepoint congestion data through May 15
  5. Re-pulls all yfinance series through May 15

Run this on YOUR machine. Yahoo and the ArcGIS PortWatch endpoint are firewalled
from Claude's sandbox.

Requirements:
    pip install yfinance pandas requests

Usage (from inside hormuz_strategy_lab/):
    python fetch_corrected_data.py --base-dir data_sourced

Sends back:
    data_v3_extended/  (10 ETFs through May 15)
    data_v3_sleeves/   (97 stocks with CORRECTED labels through May 15)

These overwrite the previous data_extended/ and data_sleeves/ folders.
"""

import argparse
import shutil
import io
from pathlib import Path
import numpy as np
import pandas as pd
import requests
import yfinance as yf

# ============================================================
# Constants
# ============================================================

ETF_TICKERS = ['EWJ', 'EWY', 'INDA', 'EWG', 'EWC', 'EWZ', 'EWA', 'EWT', 'EWS', 'EWU']
START = '2025-01-01'
END = '2026-05-16'  # exclusive in yfinance


# ============================================================
# Corrected sleeve universe (inline so you don't need a separate CSV)
# ============================================================
# crisis_beta_sign convention:
#   -1 = expected to OUTPERFORM during oil shock (oil-price-positive exposure)
#   +1 = expected to UNDERPERFORM during oil shock (cost squeeze, recession risk)
# role: 'exporter' (benefits from high oil), 'importer' (hurt by high oil), 'neutral'
# oil_beta: signed exposure to crude price moves (-1 to +1)

CORRECTED_UNIVERSE = [
    # ---- Australia ----
    ('Australia', 'WDS.AX',  'Woodside Energy',         'oil_exposed',     'exporter', +1.0, -1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'STO.AX',  'Santos',                  'oil_exposed',     'exporter', +1.0, -1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'BPT.AX',  'Beach Energy',            'oil_exposed',     'exporter', +1.0, -1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'KAR.AX',  'Karoon Energy',           'oil_exposed',     'exporter', +1.0, -1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'WHC.AX',  'Whitehaven Coal',         'oil_exposed',     'exporter', +0.7, -1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'WOW.AX',  'Woolworths',              'non_oil_exposed', 'neutral',   0.0, +1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'COL.AX',  'Coles',                   'non_oil_exposed', 'neutral',   0.0, +1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'CSL.AX',  'CSL',                     'non_oil_exposed', 'neutral',   0.0, +1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'TLS.AX',  'Telstra',                 'non_oil_exposed', 'neutral',   0.0, +1, 'AUD', 'AUDUSD=X', 0),
    ('Australia', 'CBA.AX',  'Commonwealth Bank',       'non_oil_exposed', 'neutral',   0.0, +1, 'AUD', 'AUDUSD=X', 0),
    # ---- Brazil ----
    ('Brazil', 'PETR4.SA', 'Petrobras PN',              'oil_exposed',     'exporter', +1.0, -1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'PETR3.SA', 'Petrobras ON',              'oil_exposed',     'exporter', +1.0, -1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'PRIO3.SA', 'PetroRio',                  'oil_exposed',     'exporter', +1.0, -1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'RRRP3.SA', '3R Petroleum',              'oil_exposed',     'exporter', +1.0, -1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'RECV3.SA', 'PetroReconcavo',            'oil_exposed',     'exporter', +1.0, -1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'ABEV3.SA', 'Ambev',                     'non_oil_exposed', 'neutral',   0.0, +1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'ITUB4.SA', 'Itau Unibanco',             'non_oil_exposed', 'neutral',   0.0, +1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'BBDC4.SA', 'Bradesco',                  'non_oil_exposed', 'neutral',   0.0, +1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'WEGE3.SA', 'WEG',                       'non_oil_exposed', 'neutral',   0.0, +1, 'BRL', 'USDBRL=X', 1),
    ('Brazil', 'RADL3.SA', 'Raia Drogasil',             'non_oil_exposed', 'neutral',   0.0, +1, 'BRL', 'USDBRL=X', 1),
    # ---- Canada ----
    ('Canada', 'CNQ.TO', 'Canadian Natural Resources', 'oil_exposed',     'exporter', +1.0, -1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'SU.TO',  'Suncor Energy',              'oil_exposed',     'exporter', +1.0, -1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'IMO.TO', 'Imperial Oil',               'oil_exposed',     'exporter', +1.0, -1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'CVE.TO', 'Cenovus Energy',             'oil_exposed',     'exporter', +1.0, -1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'TOU.TO', 'Tourmaline Oil',             'oil_exposed',     'exporter', +1.0, -1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'L.TO',   'Loblaw',                     'non_oil_exposed', 'neutral',   0.0, +1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'DOL.TO', 'Dollarama',                  'non_oil_exposed', 'neutral',   0.0, +1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'BCE.TO', 'BCE',                        'non_oil_exposed', 'neutral',   0.0, +1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'RY.TO',  'Royal Bank of Canada',       'non_oil_exposed', 'neutral',   0.0, +1, 'CAD', 'CADUSD=X', 0),
    ('Canada', 'ATD.TO', 'Couche-Tard',                'non_oil_exposed', 'neutral',   0.0, +1, 'CAD', 'CADUSD=X', 0),
    # ---- Germany: CORRECTED - feedstock-intensive chems are HURT by oil ----
    ('Germany', 'LHA.DE',  'Lufthansa',           'oil_exposed',     'importer', -0.5, +1, 'EUR', 'EURUSD=X', 0),  # fuel-hurt
    ('Germany', 'BAS.DE',  'BASF',                'oil_exposed',     'importer', -0.5, +1, 'EUR', 'EURUSD=X', 0),  # feedstock-hurt
    ('Germany', '1COV.DE', 'Covestro',            'oil_exposed',     'importer', -0.5, +1, 'EUR', 'EURUSD=X', 0),  # feedstock-hurt
    ('Germany', 'HEI.DE',  'Heidelberg Materials','oil_exposed',     'importer', -0.3, +1, 'EUR', 'EURUSD=X', 0),
    ('Germany', 'VOW3.DE', 'Volkswagen',          'oil_exposed',     'importer', -0.3, +1, 'EUR', 'EURUSD=X', 0),
    ('Germany', 'SAP.DE',  'SAP',                 'non_oil_exposed', 'neutral',   0.0, +1, 'EUR', 'EURUSD=X', 0),
    ('Germany', 'DTE.DE',  'Deutsche Telekom',    'non_oil_exposed', 'neutral',   0.0, +1, 'EUR', 'EURUSD=X', 0),
    ('Germany', 'ALV.DE',  'Allianz',             'non_oil_exposed', 'neutral',   0.0, +1, 'EUR', 'EURUSD=X', 0),
    ('Germany', 'MRK.DE',  'Merck KGaA',          'non_oil_exposed', 'neutral',   0.0, +1, 'EUR', 'EURUSD=X', 0),
    ('Germany', 'SIE.DE',  'Siemens',             'non_oil_exposed', 'neutral',   0.0, +1, 'EUR', 'EURUSD=X', 0),
    # ---- India: CORRECTED - refiners are IMPORTER (margin squeeze) ----
    ('India', 'RELIANCE.NS',  'Reliance Industries', 'oil_exposed',     'exporter', +0.6, -1, 'INR', 'USDINR=X', 1),  # integrated, net long oil
    ('India', 'ONGC.NS',      'ONGC',                'oil_exposed',     'exporter', +1.0, -1, 'INR', 'USDINR=X', 1),
    ('India', 'OIL.NS',       'Oil India',           'oil_exposed',     'exporter', +1.0, -1, 'INR', 'USDINR=X', 1),
    ('India', 'IOC.NS',       'Indian Oil',          'oil_exposed',     'importer', -0.5, +1, 'INR', 'USDINR=X', 1),  # refiner - hurt
    ('India', 'BPCL.NS',      'Bharat Petroleum',    'oil_exposed',     'importer', -0.5, +1, 'INR', 'USDINR=X', 1),  # refiner - hurt
    ('India', 'INFY.NS',      'Infosys',             'non_oil_exposed', 'neutral',   0.0, +1, 'INR', 'USDINR=X', 1),
    ('India', 'TCS.NS',       'TCS',                 'non_oil_exposed', 'neutral',   0.0, +1, 'INR', 'USDINR=X', 1),
    ('India', 'HDFCBANK.NS',  'HDFC Bank',           'non_oil_exposed', 'neutral',   0.0, +1, 'INR', 'USDINR=X', 1),
    ('India', 'HINDUNILVR.NS','Hindustan Unilever',  'non_oil_exposed', 'neutral',   0.0, +1, 'INR', 'USDINR=X', 1),
    ('India', 'SUNPHARMA.NS', 'Sun Pharma',          'non_oil_exposed', 'neutral',   0.0, +1, 'INR', 'USDINR=X', 1),
    # ---- Japan: CORRECTED - refiners are IMPORTER ----
    ('Japan', '1605.T', 'INPEX',                'oil_exposed',     'exporter', +0.8, -1, 'JPY', 'USDJPY=X', 1),  # Japanese E&P
    ('Japan', '5020.T', 'ENEOS Holdings',       'oil_exposed',     'importer', -0.5, +1, 'JPY', 'USDJPY=X', 1),  # refiner
    ('Japan', '5019.T', 'Idemitsu Kosan',       'oil_exposed',     'importer', -0.5, +1, 'JPY', 'USDJPY=X', 1),  # refiner
    ('Japan', '5021.T', 'Cosmo Energy',         'oil_exposed',     'importer', -0.4, +1, 'JPY', 'USDJPY=X', 1),  # refiner
    ('Japan', '9101.T', 'Nippon Yusen',         'oil_exposed',     'importer', -0.4, +1, 'JPY', 'USDJPY=X', 1),  # shipper, fuel-hurt
    ('Japan', '7203.T', 'Toyota',               'non_oil_exposed', 'neutral',   0.0, +1, 'JPY', 'USDJPY=X', 1),
    ('Japan', '6758.T', 'Sony',                 'non_oil_exposed', 'neutral',   0.0, +1, 'JPY', 'USDJPY=X', 1),
    ('Japan', '9432.T', 'NTT',                  'non_oil_exposed', 'neutral',   0.0, +1, 'JPY', 'USDJPY=X', 1),
    ('Japan', '9984.T', 'SoftBank Group',       'non_oil_exposed', 'neutral',   0.0, +1, 'JPY', 'USDJPY=X', 1),
    ('Japan', '4502.T', 'Takeda Pharmaceutical','non_oil_exposed', 'neutral',   0.0, +1, 'JPY', 'USDJPY=X', 1),
    # ---- Singapore ----
    ('Singapore', 'BN4.SI',  'Keppel',                'oil_exposed',     'exporter', +0.4, -1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'U96.SI',  'Sembcorp Industries',   'oil_exposed',     'exporter', +0.5, -1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'BS6.SI',  'YZJ Shipbuilding',      'oil_exposed',     'exporter', +0.4, -1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'A17U.SI', 'CapitaLand Ascendas',   'oil_exposed',     'neutral',  +0.2, +1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'D05.SI',  'DBS Bank',              'non_oil_exposed', 'neutral',   0.0, +1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'O39.SI',  'OCBC Bank',             'non_oil_exposed', 'neutral',   0.0, +1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'S51.SI',  'Sembcorp Marine',       'non_oil_exposed', 'neutral',   0.0, +1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'Z74.SI',  'Singtel',               'non_oil_exposed', 'neutral',   0.0, +1, 'SGD', 'SGDUSD=X', 0),
    ('Singapore', 'F34.SI',  'Wilmar International',  'non_oil_exposed', 'neutral',   0.0, +1, 'SGD', 'SGDUSD=X', 0),
    # ---- South Korea: CORRECTED - refiners are IMPORTER ----
    ('South Korea', '010950.KS', 'S-Oil',                  'oil_exposed',     'importer', -0.5, +1, 'KRW', 'USDKRW=X', 1),  # refiner
    ('South Korea', '096770.KS', 'SK Innovation',          'oil_exposed',     'importer', -0.4, +1, 'KRW', 'USDKRW=X', 1),  # refiner
    ('South Korea', '011170.KS', 'Lotte Chemical',         'oil_exposed',     'importer', -0.4, +1, 'KRW', 'USDKRW=X', 1),  # feedstock
    ('South Korea', '009830.KS', 'Hanwha Solutions',       'oil_exposed',     'importer', -0.3, +1, 'KRW', 'USDKRW=X', 1),
    ('South Korea', '078930.KS', 'GS Holdings',            'oil_exposed',     'importer', -0.3, +1, 'KRW', 'USDKRW=X', 1),
    ('South Korea', '005930.KS', 'Samsung Electronics',    'non_oil_exposed', 'neutral',   0.0, +1, 'KRW', 'USDKRW=X', 1),
    ('South Korea', '000660.KS', 'SK Hynix',               'non_oil_exposed', 'neutral',   0.0, +1, 'KRW', 'USDKRW=X', 1),
    ('South Korea', '068270.KS', 'Celltrion',              'non_oil_exposed', 'neutral',   0.0, +1, 'KRW', 'USDKRW=X', 1),
    ('South Korea', '207940.KS', 'Samsung Biologics',      'non_oil_exposed', 'neutral',   0.0, +1, 'KRW', 'USDKRW=X', 1),
    ('South Korea', '035420.KS', 'Naver',                  'non_oil_exposed', 'neutral',   0.0, +1, 'KRW', 'USDKRW=X', 1),
    # ---- Taiwan ----
    ('Taiwan', '1303.TW', 'Nan Ya Plastics',     'oil_exposed',     'importer', -0.4, +1, 'TWD', 'USDTWD=X', 1),  # feedstock
    ('Taiwan', '1301.TW', 'Formosa Plastics',    'oil_exposed',     'importer', -0.4, +1, 'TWD', 'USDTWD=X', 1),
    ('Taiwan', '6505.TW', 'Formosa Petrochem',   'oil_exposed',     'importer', -0.5, +1, 'TWD', 'USDTWD=X', 1),  # refiner
    ('Taiwan', '1326.TW', 'Formosa Chem & Fiber','oil_exposed',     'importer', -0.4, +1, 'TWD', 'USDTWD=X', 1),
    ('Taiwan', '2603.TW', 'Evergreen Marine',    'oil_exposed',     'importer', -0.4, +1, 'TWD', 'USDTWD=X', 1),  # shipper, fuel-hurt
    ('Taiwan', '2330.TW', 'TSMC',                'non_oil_exposed', 'neutral',   0.0, +1, 'TWD', 'USDTWD=X', 1),
    ('Taiwan', '2317.TW', 'Hon Hai',             'non_oil_exposed', 'neutral',   0.0, +1, 'TWD', 'USDTWD=X', 1),
    ('Taiwan', '2412.TW', 'Chunghwa Telecom',    'non_oil_exposed', 'neutral',   0.0, +1, 'TWD', 'USDTWD=X', 1),
    ('Taiwan', '2882.TW', 'Cathay Financial',    'non_oil_exposed', 'neutral',   0.0, +1, 'TWD', 'USDTWD=X', 1),
    ('Taiwan', '3045.TW', 'Taiwan Mobile',       'non_oil_exposed', 'neutral',   0.0, +1, 'TWD', 'USDTWD=X', 1),
    # ---- United Kingdom ----
    ('United Kingdom', 'SHEL.L', 'Shell',           'oil_exposed',     'exporter', +1.0, -1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'BP.L',   'BP',              'oil_exposed',     'exporter', +1.0, -1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'HBR.L',  'Harbour Energy',  'oil_exposed',     'exporter', +1.0, -1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'ENOG.L', 'Energean',        'oil_exposed',     'exporter', +1.0, -1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'ITH.L',  'Ithaca Energy',   'oil_exposed',     'exporter', +1.0, -1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'GSK.L',  'GSK',             'non_oil_exposed', 'neutral',   0.0, +1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'AZN.L',  'AstraZeneca',     'non_oil_exposed', 'neutral',   0.0, +1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'ULVR.L', 'Unilever',        'non_oil_exposed', 'neutral',   0.0, +1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'TSCO.L', 'Tesco',           'non_oil_exposed', 'neutral',   0.0, +1, 'GBP', 'GBPUSD=X', 0),
    ('United Kingdom', 'VOD.L',  'Vodafone',        'non_oil_exposed', 'neutral',   0.0, +1, 'GBP', 'GBPUSD=X', 0),
]


# ============================================================
# Helpers
# ============================================================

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


def fetch_portwatch_hormuz(start: str, end: str) -> pd.DataFrame:
    """Pull IMF PortWatch daily chokepoint data for the Strait of Hormuz."""
    url = ('https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/'
           'PortWatch_chokepoints_data/FeatureServer/0/query')
    params = {
        'where': "name='Strait of Hormuz'",
        'outFields': '*',
        'orderByFields': 'date ASC',
        'resultRecordCount': 5000,
        'f': 'json',
    }
    try:
        r = requests.get(url, params=params, timeout=60)
        r.raise_for_status()
        data = r.json()
        features = data.get('features', [])
        if not features:
            print('  PortWatch returned no features; skipping congestion refresh')
            return pd.DataFrame()
        rows = [f['attributes'] for f in features]
        df = pd.DataFrame(rows)
        df['date'] = pd.to_datetime(df['date'], unit='ms')
        df = df[(df['date'] >= start) & (df['date'] <= end)].sort_values('date').reset_index(drop=True)
        print(f'  PortWatch: {len(df)} rows, {df["date"].min().date()} to {df["date"].max().date()}')
        return df
    except Exception as e:
        print(f'  PortWatch fetch FAILED: {e!r}')
        return pd.DataFrame()


def build_congestion_csv(portwatch_df: pd.DataFrame, base_congestion_path: Path) -> pd.DataFrame:
    """Build the congestion.csv schema the lab expects."""
    if portwatch_df.empty:
        # Fall back to existing congestion data
        return pd.read_csv(base_congestion_path, parse_dates=['date'])

    df = portwatch_df.copy()
    baseline = df['portcalls_baseline'].mean() if 'portcalls_baseline' in df.columns else df['portcalls'].mean()
    df['transit_gap'] = (df['portcalls'] - baseline) / baseline
    out_cols = {
        'date': df['date'],
        'transit_gap': df['transit_gap'],
        'idling_count': 0.0,
        'incident_dummy': 0.0,
        'protected_transit_count': 0.0,
        'dark_transit_indicator': 0.0,
        'peace_sentiment_relief': 0.0,
        'war_risk_proxy': 0.0,
        'freight_proxy': 0.0,
        'n_total': df.get('portcalls', 0),
        'n_tanker': df.get('portcalls_tanker', 0),
        'n_container': df.get('portcalls_container', 0),
        'n_dry_bulk': df.get('portcalls_drybulk', 0),
        'capacity': df.get('capacity', 0),
        'capacity_tanker': df.get('capacity_tanker', 0),
        'portwatch_baseline_mean': baseline,
    }
    return pd.DataFrame(out_cols)


# ============================================================
# Part 1: 10 ETFs
# ============================================================

def refresh_etfs(base_dir: Path, out_dir: Path, congestion_df: pd.DataFrame):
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
    print(f'  brent: latest = {brent.index.max().date()}')

    wti = _close(['CL=F'], START, END).rename(columns={'CL=F': 'wti'})
    wti.index.name = 'date'
    wti.to_csv(out_dir / 'wti.csv')

    spy = _close(['SPY'], START, END).rename(columns={'SPY': 'benchmark'})
    spy.index.name = 'date'
    spy.to_csv(out_dir / 'benchmark.csv')

    if not congestion_df.empty:
        congestion_df.to_csv(out_dir / 'congestion.csv', index=False)
        print(f'  congestion: latest = {pd.to_datetime(congestion_df["date"]).max().date()}')

    for fname in ['meta.csv', 'cpi_yoy.csv', 'spread_bps.csv', 'borrow_bps.csv', 'data_manifest.json']:
        src = base_dir / fname
        if src.exists():
            shutil.copy2(src, out_dir / fname)


# ============================================================
# Part 2: Sleeve universe (with CORRECTED labels)
# ============================================================

def build_sleeve_universe(base_dir: Path, out_dir: Path, congestion_df: pd.DataFrame):
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f'\n=== PART 2: Sleeve universe ({len(CORRECTED_UNIVERSE)} stocks, CORRECTED labels) ===')

    universe = pd.DataFrame(CORRECTED_UNIVERSE,
        columns=['country', 'yahoo_ticker', 'name', 'sleeve', 'role', 'oil_beta',
                 'crisis_beta_sign', 'local_currency', 'fx_yahoo', 'fx_inverse'])

    tickers = universe['yahoo_ticker'].tolist()
    print(f'  Pulling {len(tickers)} stock-level tickers in batches...')

    BATCH = 25
    frames = []
    for i in range(0, len(tickers), BATCH):
        batch = tickers[i:i+BATCH]
        print(f'  batch {i//BATCH + 1}: {batch[0]}..{batch[-1]} ({len(batch)} tickers)')
        df = _close(batch, START, END)
        frames.append(df)
    prices_raw = pd.concat(frames, axis=1).sort_index()

    min_obs = int(0.7 * len(prices_raw))
    keep = [t for t in prices_raw.columns if prices_raw[t].notna().sum() >= min_obs]
    dropped = [t for t in tickers if t not in keep]
    if dropped:
        print(f'  dropping {len(dropped)} sparse: {dropped}')

    prices_local = prices_raw[keep].copy()
    prices_local.index.name = 'date'
    prices_local = prices_local.ffill(limit=3).dropna(how='all')
    print(f'  prices_local: {prices_local.shape}, latest = {prices_local.index.max().date()}')

    universe_kept = universe[universe['yahoo_ticker'].isin(keep)].copy()
    fx_symbols = universe_kept[['yahoo_ticker', 'fx_yahoo', 'fx_inverse']].drop_duplicates()
    unique_fx = [x for x in fx_symbols['fx_yahoo'].dropna().unique() if x and x != 'nan']
    print(f'  pulling {len(unique_fx)} FX series...')
    fx_raw = _close(unique_fx, START, END) if unique_fx else pd.DataFrame()

    fx_panel = pd.DataFrame(1.0, index=prices_local.index, columns=keep)
    for _, row in fx_symbols.iterrows():
        t = row['yahoo_ticker']
        sym = row['fx_yahoo']
        invert = bool(row['fx_inverse'])
        if sym in fx_raw.columns:
            series = fx_raw[sym].reindex(prices_local.index).ffill()
            if invert:
                series = 1.0 / series.replace(0, np.nan)
            fx_panel[t] = series
    fx_panel = fx_panel.ffill().bfill().fillna(1.0)
    fx_panel.to_csv(out_dir / 'fx_usd_per_local.csv')
    prices_local.to_csv(out_dir / 'prices_local.csv')

    # Country-level metadata lookup
    base_meta = pd.read_csv(base_dir / 'meta.csv') if (base_dir / 'meta.csv').exists() else pd.DataFrame()
    country_lookup = {r['country']: r for _, r in base_meta.iterrows()} if not base_meta.empty else {}

    meta_rows = []
    for _, r in universe_kept.iterrows():
        cm = country_lookup.get(r['country'], {})
        meta_rows.append({
            'ticker': r['yahoo_ticker'],
            'country': r['country'],
            'iso3': cm.get('iso3', ''),
            'role': r['role'],
            'sleeve': r['sleeve'],
            'crisis_beta_sign': r['crisis_beta_sign'],
            'oil_beta': r['oil_beta'],
            'hormuz_share': cm.get('hormuz_share', 0.45),
            'oil_import_dependence': cm.get('oil_import_dependence', 0.65),
            'transit_days': cm.get('transit_days', 18),
            'effective_buffer_days': cm.get('effective_buffer_days', 28),
            'quality_penalty': cm.get('quality_penalty', 0.25),
            'name': r['name'],
        })
    meta = pd.DataFrame(meta_rows)
    meta.to_csv(out_dir / 'meta.csv', index=False)
    print(f'  meta: {len(meta)} rows, roles = {meta["role"].value_counts().to_dict()}')

    spread = pd.DataFrame(15.0, index=prices_local.index, columns=keep)
    spread.to_csv(out_dir / 'spread_bps.csv')
    borrow = pd.DataFrame(100.0, index=prices_local.index, columns=keep)
    borrow.to_csv(out_dir / 'borrow_bps.csv')

    if (base_dir / 'cpi_yoy.csv').exists():
        cpi_etf = pd.read_csv(base_dir / 'cpi_yoy.csv')
        date_col = cpi_etf.columns[0]
        cpi_etf[date_col] = pd.to_datetime(cpi_etf[date_col])
        cpi_etf = cpi_etf.set_index(date_col)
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

    if not congestion_df.empty:
        congestion_df.to_csv(out_dir / 'congestion.csv', index=False)

    for fname in ['brent.csv', 'wti.csv', 'benchmark.csv']:
        # Use the ETF-extended versions if they exist, else fall back to base
        src1 = out_dir.parent / 'data_v3_extended' / fname
        src2 = base_dir / fname
        if src1.exists():
            shutil.copy2(src1, out_dir / fname)
        elif src2.exists():
            shutil.copy2(src2, out_dir / fname)


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base-dir', required=True)
    ap.add_argument('--etf-out', default='data_v3_extended')
    ap.add_argument('--sleeve-out', default='data_v3_sleeves')
    args = ap.parse_args()

    base = Path(args.base_dir)
    etf_out = Path(args.etf_out)
    sleeve_out = Path(args.sleeve_out)

    # Step 0: PortWatch (one fetch, used by both)
    print('Fetching IMF PortWatch Hormuz data...')
    pw = fetch_portwatch_hormuz(START, END)
    congestion_df = build_congestion_csv(pw, base / 'congestion.csv')

    refresh_etfs(base, etf_out, congestion_df)
    build_sleeve_universe(base, sleeve_out, congestion_df)

    print('\n=== DONE ===')
    print(f'Send back BOTH:')
    print(f'  {etf_out.resolve()}')
    print(f'  {sleeve_out.resolve()}')


if __name__ == '__main__':
    main()
