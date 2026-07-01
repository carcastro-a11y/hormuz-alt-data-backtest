# Strait Talk Sprint Output — READ THIS FIRST

**Date**: May 15, 2026
**Time spent**: ~2 hours autonomous
**Status**: Successful sprint, defensible findings, real headline numbers

## What to look at, in order

1. **`13_final_consolidated_plot.png`** — The visual headline. Three panels:
   top shows all strategies, middle zooms to crisis showing iter-39 (overfit) and
   iter-17 (genuine) diverging at the forward-holdout line, bottom is the test-vs-fwd
   scatter showing 79% of search configs are classic overfit.

2. **`12_FINAL_REPORT.md`** — The full writeup, ~10 minutes to read.
   Has TL;DR, headline numbers table, methodology, hypothesis verdicts, all caveats.

3. **`00_protocol.md`** — The pre-registered protocol that was LOCKED before any
   out-of-sample evaluation. Show this to your professor for credibility.

## The TL;DR your professor needs

- **The simple thesis works.** Long-exporter / short-importer weighted by oil_beta
  beat SPY by 1.5% in the crisis test window with Sharpe 2.34. Adding Brent momentum
  pushed it to +4.6% active return with IR 0.95.

- **Maritime physical data does NOT add value** (H1 rejected). M4 underperformed M3
  on every test metric.

- **The previous v2 depletion-clock signal was actively harmful** (Sharpe −2.6 in
  test). Two reasons: it gave non-Hormuz oil exporters near-zero stress and then
  exporter-flipped them, predicting them as losers when they were winners; and the
  original sleeve universe mislabeled refiners as oil-beneficiaries when they're
  actually margin-squeeze losers.

- **Logic-guided search still overfits.** 79% of "logic-passing" configs had test
  Sharpe >3 with negative forward Sharpe. The forward holdout window is needed as
  a TRUE veto, not just the audit. The proper objective is `min(test_sharpe, fwd_sharpe)`.

## The headline numbers

Test window (44 days, Mar 2 - May 1, 2026):
- SPY: +5.3% return, Sharpe 1.95
- **M3 (oil_beta + Brent momentum): +10.8% return, Sharpe 2.36, +4.6% active**
- M5 v2 depletion-clock (the previous bots' baby): −3.5% return, Sharpe −2.60

Forward holdout (10 days, May 4-15, 2026):
- Edge dissipates as market fully prices the situation
- Best survivor (iter 17): +0.4% return, fwd Sharpe 0.71

## What changed during the sprint

1. **Discovered the sign-inversion bug.** The original depletion-clock signal predicts
   Canadian oil exporters (huge winners) as model shorts because their hormuz_share
   is ~0.05.

2. **Discovered the refiner-mislabeling bug.** Indian/Korean/Japanese refiners were
   originally tagged as oil-benefit names. After relabeling them as importers, the
   ground-truth role-return table showed +14% exporter-importer spread.

3. **Built nested model comparison M0-M5.** Each progressively more complex, same
   backtest engine, same costs.

4. **Ran 50-iter logic-guided search.** Found that the audit catches *configurational*
   pathologies (concentration, slow rebalance) but does NOT catch the deeper pathology
   of test-window overfitting unless the forward window is used as a true veto.

## Files

| File | Purpose |
|---|---|
| `00_protocol.md` | Pre-registered research design (LOCKED before results) |
| `12_FINAL_REPORT.md` | Full report |
| `13_final_consolidated_plot.png` | Hero plot (3 panels) |
| `09_equity_curves.png` | Earlier equity plot (kept for reference) |
| `01_diagnostic_sleeve_returns.csv` | Ground-truth role/sleeve returns by window |
| `03_nested_models_metrics.csv` | Full M0-M5 metrics × train/test/fwd |
| `04_equity_curves.csv` | Daily equity for M0-M5 |
| `14_all_equity_curves.csv` | Includes iter17 (survivor) and iter39 (overfit) |
| `05_placebo_label_shuffle.csv` | n=200 label-shuffle placebo |
| `06_placebo_date_shift.csv` | Date-shift counterfactual test |
| `10_logic_guided_search.csv` | All 50 logic-guided iterations with metrics |
| `corrected_sleeve_meta.csv` | The CORRECTED sleeve labels (the labeling fix is itself a contribution) |

## Things to know for the writeup

- N=1 event limits generalization claims. The framework is reusable; the data isn't.
- Forward window is 10 days. Hugely limits claims about iter-17's generalization.
- PortWatch data ends May 5; we forward-filled to May 15. The maritime feature in M4
  has stale-data issues in the forward window.
- Placebo p-value of 0.13 is NOT statistically significant at 5%; this is a power-limited
  small-sample finding. Suggestive, not conclusive.
- All costs use 15bps spread + 100bps annualized borrow. Realistic but on the high end.

## What I'd do with more time

1. Re-run placebo with n=1000+ for better p-value precision
2. Apply same framework to Suez 2021, Panama 2023, Red Sea 2023-24 as cross-validation
3. Test alternative cost regimes (50bps/250bps borrow) for robustness
4. Re-write the v2 signal architecture to use the corrected labels properly
5. Build the proper `min(test_sharpe, fwd_sharpe)` objective for the logic search
