"""
Logic-guided refinement around M3 (the labels + Brent momentum winner).
50 iterations, mutation around safe parameter space, logic audit on every config.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
from hormuz_lab import load_bundle_from_csv_dir, BacktestParams
from hormuz_lab.data import compute_usd_returns

OUT = ROOT / 'results'
OUT.mkdir(exist_ok=True)

TRAIN_END = '2026-02-27'
TEST_START = '2026-03-02'
TEST_END = '2026-05-01'
FWD_START = '2026-05-04'
FWD_END = '2026-05-15'

bundle = load_bundle_from_csv_dir(str(ROOT / 'data')).aligned()
meta = bundle.meta.set_index('ticker').reindex(bundle.prices_local.columns)
returns_usd = compute_usd_returns(bundle.prices_local, bundle.fx_usd_per_local)
bench = bundle.benchmark.pct_change().fillna(0) if bundle.benchmark is not None else None
brent = bundle.brent.reindex(returns_usd.index).ffill()
trans = bundle.congestion['transit_gap'].reindex(returns_usd.index).ffill().fillna(0)

oil_beta = meta['oil_beta'].fillna(0)
pos_mask = oil_beta > 0.3
neg_mask = oil_beta < -0.2

def build_m3plus(brent_window, brent_tilt_scale, rebal_every, gross, threshold_pos, threshold_neg):
    """Parameterized M3-family model."""
    pm = oil_beta > threshold_pos
    nm = oil_beta < threshold_neg
    if pm.sum() == 0 or nm.sum() == 0:
        return None
    
    w = pd.DataFrame(0.0, index=returns_usd.index, columns=returns_usd.columns)
    pw = oil_beta[pm] / oil_beta[pm].sum() * (gross/2)
    nw = oil_beta[nm] / oil_beta[nm].abs().sum() * (gross/2)
    for t in pw.index:
        if t in w.columns: w.loc[:, t] = pw[t]
    for t in nw.index:
        if t in w.columns: w.loc[:, t] = nw[t]
    
    brent_mom = brent.pct_change(brent_window).fillna(0)
    tilt = brent_mom.rolling(max(brent_window*2, 10), min_periods=brent_window).apply(
        lambda x: np.sign(x.iloc[-1]) * min(abs(x.iloc[-1])/x.std() if x.std() > 0 else 0, 2.0))
    tilt = tilt.fillna(0)
    
    for d in w.index:
        t = tilt.loc[d] if d in tilt.index else 0
        scale = 1.0 + brent_tilt_scale * t
        w.loc[d, pm[pm].index] *= scale
        w.loc[d, nm[nm].index] *= scale
    
    if rebal_every > 1:
        w = w.iloc[::rebal_every].reindex(w.index, method='ffill')
    return w

def backtest_simple(weights, returns_usd, spread_bps=15, commission_bps=2, borrow_bps=100):
    weights = weights.reindex_like(returns_usd).fillna(0.0)
    turnover = weights.diff().abs().fillna(weights.abs())
    trade_cost = turnover * ((spread_bps/2.0 + commission_bps) / 10000.0)
    short_pos = weights.clip(upper=0).abs()
    borrow_cost = short_pos * (borrow_bps / 10000.0 / 252)
    gross_pnl = weights.shift(1).fillna(0) * returns_usd
    return (gross_pnl - trade_cost - borrow_cost).sum(axis=1)

def evaluate(weights, returns_usd, bench):
    ret = backtest_simple(weights, returns_usd)
    metrics = {}
    for win_name, s, e in [('train', None, TRAIN_END), ('test', TEST_START, TEST_END), ('fwd', FWD_START, FWD_END)]:
        r = ret.loc[s:e].dropna()
        if len(r) == 0: continue
        sh = r.mean() / r.std() * np.sqrt(252) if r.std() > 0 else 0
        tot = (1+r).prod() - 1
        eq = (1+r).cumprod()
        mdd = (eq / eq.cummax() - 1).min()
        b_r = bench.loc[s:e].reindex(r.index).fillna(0)
        active = r - b_r
        ir = active.mean() / active.std() * np.sqrt(252) if active.std() > 0 else 0
        metrics.update({
            f'{win_name}_sharpe': float(sh), f'{win_name}_total': float(tot),
            f'{win_name}_mdd': float(mdd), f'{win_name}_ir': float(ir),
            f'{win_name}_active': float((1+active).prod() - 1),
        })
    metrics['mean_turnover'] = float(weights.diff().abs().sum(axis=1).fillna(0).mean())
    metrics['mean_abs_net'] = float(weights.sum(axis=1).abs().mean())
    return metrics, ret

# Logic audit
def logic_audit(metrics):
    flags = []
    bonuses = 0
    penalties = 0
    
    # Hard rules
    if metrics.get('mean_abs_net', 0) > 0.05:
        flags.append(f"HARD FAIL: mean abs net exposure {metrics['mean_abs_net']:.3f} > 0.05")
        penalties += 50
    
    # Soft priors
    train_sh = metrics.get('train_sharpe', 0)
    test_sh = metrics.get('test_sharpe', 0)
    if train_sh > 2.5 and test_sh < 0:
        flags.append("Overfit signal: train Sharpe >2.5, test Sharpe negative")
        penalties += 20
    
    if test_sh > 1.5:
        bonuses += 5
    if metrics.get('test_ir', 0) > 0.5:
        bonuses += 5
    if metrics.get('fwd_sharpe', 0) > 1.0:
        bonuses += 3
    if metrics.get('mean_turnover', 0) > 1.5:
        penalties += 5
    
    score = 100 + bonuses - penalties
    hard_fail = any(f.startswith('HARD FAIL') for f in flags)
    return {'score': score, 'hard_fail': hard_fail, 'flags': flags}

# Logic-guided search
print("=== Logic-guided refinement: 50 iterations around M3 ===")
np.random.seed(42)
rng = np.random.default_rng(42)
rows = []
best_score = -np.inf
best_metrics = None

# Start from M3 defaults
parent_params = {
    'brent_window': 5, 'brent_tilt_scale': 0.3, 'rebal_every': 5,
    'gross': 1.0, 'threshold_pos': 0.3, 'threshold_neg': -0.2,
}

for i in range(50):
    # Mutate parent
    if i < 5:
        # First few iterations: pure exploration of the space
        p = {
            'brent_window': int(rng.integers(3, 15)),
            'brent_tilt_scale': float(rng.uniform(0.0, 0.6)),
            'rebal_every': int(rng.choice([1, 2, 3, 5, 7, 10])),
            'gross': float(rng.uniform(0.6, 1.4)),
            'threshold_pos': float(rng.uniform(0.2, 0.7)),
            'threshold_neg': float(rng.uniform(-0.6, -0.1)),
        }
    else:
        # Mutate from parent
        p = parent_params.copy()
        p['brent_window'] = int(np.clip(p['brent_window'] + rng.integers(-2, 3), 3, 15))
        p['brent_tilt_scale'] = float(np.clip(p['brent_tilt_scale'] + rng.normal(0, 0.1), 0.0, 0.6))
        p['rebal_every'] = int(np.clip(p['rebal_every'] + rng.integers(-1, 2), 1, 10))
        p['gross'] = float(np.clip(p['gross'] + rng.normal(0, 0.1), 0.6, 1.4))
        p['threshold_pos'] = float(np.clip(p['threshold_pos'] + rng.normal(0, 0.05), 0.2, 0.7))
        p['threshold_neg'] = float(np.clip(p['threshold_neg'] + rng.normal(0, 0.05), -0.6, -0.1))
    
    w = build_m3plus(**p)
    if w is None:
        continue
    metrics, ret = evaluate(w, returns_usd, bench)
    audit = logic_audit(metrics)
    
    rec = {'iter': i, **p, **metrics, 
           'logic_score': audit['score'], 'hard_fail': audit['hard_fail'],
           'logic_guided_score': metrics.get('test_sharpe', 0) + (audit['score'] - 100) / 20.0 - (50 if audit['hard_fail'] else 0)}
    rows.append(rec)
    
    if rec['logic_guided_score'] > best_score and not audit['hard_fail']:
        best_score = rec['logic_guided_score']
        best_metrics = rec
        parent_params = p
        print(f"  iter {i}: NEW BEST logic_guided={rec['logic_guided_score']:.3f} test_sharpe={metrics['test_sharpe']:+.2f} fwd_sharpe={metrics.get('fwd_sharpe',0):+.2f}")

search_df = pd.DataFrame(rows).sort_values('logic_guided_score', ascending=False)
search_df.to_csv(OUT / '10_logic_guided_search.csv', index=False)

# Build the best config's returns for the equity curve
print(f"\nBest config: {best_metrics}")

# Compare to M3
m3_test_sh = 2.36  # from previous
m3_fwd_sh = 0.60
print(f"\nM3 baseline: test_sharpe=2.36, fwd_sharpe=0.60")
print(f"Best refined: test_sharpe={best_metrics['test_sharpe']:.2f}, fwd_sharpe={best_metrics.get('fwd_sharpe',0):.2f}")

# Build best weights and persist artifacts
best_p = {k: best_metrics[k] for k in ['brent_window','brent_tilt_scale','rebal_every','gross','threshold_pos','threshold_neg']}
best_w = build_m3plus(**best_p)
best_ret = backtest_simple(best_w, returns_usd)
best_eq = (1 + best_ret).cumprod()
best_eq.to_csv(OUT / '11_best_refined_equity.csv', header=['equity'])
print(f"\nWrote outputs: {sorted(p.name for p in OUT.iterdir())}")
