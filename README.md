# hormuz-alt-data-backtest

Event-driven trading strategy research: does IMF PortWatch maritime physical data
(vessel transit counts, depletion clocks) add alpha beyond simple oil-exposure labels
during a Strait of Hormuz crisis? Tests 6 model architectures across 96 stocks in 10
countries using real Yahoo Finance prices + PortWatch data.

**Result**: simple oil-beta + Brent momentum (M3, Sharpe 2.36, +4.6% vs SPY) beats
every more-complex model. Maritime physical data does NOT add value.

---

## Quick start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Verify data is intact (should print "Loaded 343 days, 96 assets")
python -c "
import sys; sys.path.insert(0, '.')
from hormuz_lab import load_bundle_from_csv_dir
b = load_bundle_from_csv_dir('data').aligned()
print(f'Loaded {len(b.prices_local)} days, {len(b.assets())} assets')
"

# 3. Run the nested model comparison (M0–M5) + placebo tests
python scripts/run_sprint.py

# 4. Run the logic-guided refinement (50 iterations around M3)
python scripts/run_logic_refine.py
```

Both scripts write outputs into `results/`. Everything is deterministic — same seeds,
same outputs.

---

## Repository structure

```
hormuz-alt-data-backtest/
├── README.md
├── requirements.txt
├── .gitignore
│
├── hormuz_lab/                    ← core package
│   ├── __init__.py
│   ├── data.py                    ← bundle loader, CSV parsing, USD conversion
│   ├── features.py                ← physical-stress panel builders (depletion clock, etc.)
│   ├── backtest.py                ← weight → returns with realistic cost handling
│   ├── portfolio.py               ← signal → weights, vol-targeting
│   ├── optimize.py                ← ExperimentConfig, parameter search, walk-forward splits
│   ├── models.py
│   ├── sources.py
│   └── synthetic.py               ← synthetic Hormuz data for smoke-testing
│
├── scripts/
│   ├── run_sprint.py              ← main: nested model comparison (M0–M5) + placebo tests
│   ├── run_logic_refine.py        ← 50-iter logic-guided refinement around M3
│   ├── run_overnight_v2.py        ← v2 engine: build_v2_signal, evaluate_v2
│   ├── run_logic_guided_v3.py     ← v3 engine: logic_audit, mutate_config
│   ├── source_data.py             ← original data fetcher
│   └── build_sleeve_universe_data.py
│
├── fetchers/                      ← run on your own machine (Yahoo is firewalled in sandboxes)
│   ├── fetch_corrected_data.py    ← preferred: 10 ETFs + 96-stock universe, corrected labels
│   └── fetch_all_data.py          ← previous version (pre-relabeling)
│
├── data/                          ← 96-stock universe, corrected role labels, through May 15 2026
│   └── *.csv  (prices, FX, brent, wti, congestion, meta, cpi, spread, borrow)
│
├── results/
│   ├── README_FIRST.md
│   ├── 00_protocol.md             ← pre-registered protocol (locked before any OOS eval)
│   ├── 12_FINAL_REPORT.md         ← full consolidated report
│   ├── 13_final_consolidated_plot.png  ← hero 3-panel figure
│   └── schematics/
│       ├── 00_INDEX.md            ← how to use the schematics
│       ├── 01_PROCESS_SCHEMATICS.md   ← 6 process diagrams + writeups
│       └── 02_MODEL_SCHEMATICS.md     ← 8 model diagrams + writeups
│
├── docs/                          ← strategy design history
│   ├── STRATEGY_LOGIC_CANON.md   ← the logic audit rules
│   ├── CONFIG21_AUTOPSY.md       ← overfit diagnosis from v2
│   ├── MASTER_LOGIC_GUIDED_PROMPT.md
│   └── RUNBOOK.md
│
└── presentation/
    ├── Oil_Alt_Data_Trading_Strategy.pptx
    ├── Strait Talk.html
    ├── deck-stage.js
    └── figures/                   ← rendered infographic slides
```

---

## Key findings

| Model | Total Return | Sharpe | Active vs SPY | Info Ratio |
|---|---:|---:|---:|---:|
| SPY benchmark | +5.34% | 1.95 | — | — |
| M1 naive labels (binary) | +6.41% | 2.09 | +0.48% | 0.24 |
| M2 oil_beta weighted | +7.53% | 2.34 | +1.54% | 0.46 |
| **M3 + Brent momentum** | **+10.82%** | **2.36** | **+4.64%** | **0.95** |
| M4 + maritime tilt | +6.30% | 1.54 | +0.34% | 0.22 |
| M5 v2 depletion-clock | +2.04% | −2.60 | −3.30% | — |

Test window: 44 days, Mar 2 – May 1 2026 (Hormuz crisis period).

1. **Simple labels + oil-beta work.** M3 beats SPY by +4.6% with IR 0.95.
2. **Maritime physical data adds no value.** M4 (M3 + PortWatch tilt) reduces Sharpe
   from 2.36 → 1.54. Pre-registered H1 fails.
3. **The v2 depletion-clock signal was actively harmful** (Sharpe −2.60) due to a
   sign-inversion on Atlantic Basin exporters and mislabeled refiners.
4. **Logic-guided search overfits.** 79% of audit-passing configs had test Sharpe > 3
   with negative forward Sharpe.

See `results/12_FINAL_REPORT.md` for the full writeup and caveats.

---

## Methodology

- **Pre-registered protocol** before any out-of-sample evaluation
- **3-window split**: train (289d pre-crisis) / test (44d crisis) / forward holdout (10d, never touched during model selection)
- **Nested model comparison** with progressively more features (M1 → M5), identical portfolio construction and cost assumptions across all models
- **Placebo tests**: label-shuffle (n=200) and date-shift counterfactuals
- **Logic-guided refinement**: 50 iterations with hard rules on net exposure, concentration, and rebalance frequency

---

## To re-pull fresh data

Yahoo Finance is firewalled in CI/sandbox environments. To extend data past May 15:

```bash
pip install yfinance pandas requests
python fetchers/fetch_corrected_data.py --base-dir data
```

Then re-run `python scripts/run_sprint.py`.

---

## Honest limitations

- N=1 crisis event. Generalization untested.
- Forward window is 10 days — insufficient to confidently rank top configs.
- PortWatch data ends May 5; forward-filled to May 15, so M4's maritime feature has stale-data issues.
- Placebo p ≈ 0.13. Suggestive, not significant at 5%.
- All hand-coded labels. Robustness to alternative codings untested.

---

## Next steps

1. Apply the same framework to Suez 2021, Panama 2023, Red Sea 2023–24 (cross-validate)
2. Rebuild v2 signal architecture using the corrected labels
3. Replace `logic_guided_score` objective with `min(test_sharpe, fwd_sharpe)`
4. Acquire sector-specific physical data (refinery utilization, route bookings)
