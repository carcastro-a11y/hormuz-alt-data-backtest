# Strait Talk — Pre-Registered Research Protocol
**Locked at: 2026-05-15 22:17 UTC**
**Author: Claude (autonomous sprint with user pre-approval)**

This document is written BEFORE any out-of-sample evaluation. Locking it down protects
the experiment from researcher-degrees-of-freedom inflation.

## Research Question

> Does maritime-physical data (PortWatch vessel transits, depletion clocks, congestion
> proxies) add predictive value beyond simple oil-exposure labels (importer/exporter
> classification + oil_beta) for forecasting equity cross-section during the
> February-May 2026 Strait of Hormuz crisis?

## Hypotheses (pre-registered)

**H0 (null):** The simple labels-only long-short strategy explains the cross-section as
well as any maritime-augmented model after correcting for multiple comparisons.

**H1 (maritime tilt):** Adding maritime features (transit_gap, depletion, oil-momentum)
as a tilt on top of labels-only improves crisis-period Sharpe and active return.

**H2 (timing):** Maritime features specifically help identify the *timing* of position
adjustments (which week to add/remove exposure) even if they don't change the average
direction.

## Universe and Data

- **Tickers**: 96 stocks across 10 countries (Australia, Brazil, Canada, Germany,
  India, Japan, Singapore, South Korea, Taiwan, UK). 47 oil-exposed, 49 non-oil-exposed.
  After role correction: 26 exporters, 20 importers, 50 neutrals.
- **Date range**: Jan 2025 to May 15, 2026 (343 trading days).
- **Crisis period**: Feb 28, 2026 (Operation Epic Fury) to present.
- **Prices**: yfinance close-to-close, auto-adjusted, converted to USD.
- **Maritime data**: IMF PortWatch Strait of Hormuz daily transits. May 6-15 forward-filled
  from May 5 because PortWatch ArcGIS endpoint was unreachable.
- **Benchmark**: SPY.

## Train/Test/Forward Split (LOCKED)

- **Training window**: Jan 2, 2025 to Feb 27, 2026 (pre-crisis, 289 trading days)
- **Test window**: Mar 2, 2026 to May 1, 2026 (crisis, ~44 trading days)
- **Forward holdout window**: May 4, 2026 to May 15, 2026 (10 trading days, **NEVER**
  touched during parameter selection)

## Models Compared (4 architectures, NESTED)

All use the same portfolio construction (country-neutral rank, dollar-neutral after caps,
weekly rebalance, 100 bps borrow / 15 bps spread) and the same backtest engine. The
ONLY thing that varies is the signal.

1. **M0 — Benchmark**: hold SPY long-only (the index against which active return is measured)
2. **M1 — Naive labels**: long all role=exporter, short all role=importer, equal weight,
   daily rebalance. Zero parameters.
3. **M2 — Oil-beta**: weight each stock by its declared `oil_beta` (signed exposure to
   Brent), long-short, dollar-neutral. One parameter (gross exposure).
4. **M3 — Labels + Brent momentum**: M2 plus a 5-day Brent momentum tilt. Two parameters.
5. **M4 — Labels + maritime tilt**: M3 plus a PortWatch transit_gap tilt. Three parameters.
6. **M5 — Full depletion-clock signal**: the v2 handcrafted signal with default weights.
   Many parameters but FIXED at v2 defaults (no search).

## Success Criteria (LOCKED)

The maritime data adds value IF AND ONLY IF:
- M4 test Sharpe > M3 test Sharpe by at least 0.3, AND
- M4 forward-holdout Sharpe is also > M3, AND
- M4 information ratio (vs M3) > 0.5 in the test period, AND
- The result survives a placebo test (random shuffles of meta labels)

Otherwise, we report a null finding: "Simple oil-exposure labels capture the bulk of the
cross-sectional crisis signal; maritime-physical data does not add measurable predictive
value at this sample size."

## Placebo Tests (all required to pass for any positive claim)

1. **Label shuffle**: Randomly permute role assignments across stocks (preserving total
   counts). Re-run M4. Sharpe must collapse to ≤ 0.5 in 95% of permutations.
2. **Date shift**: Pretend the crisis started Jan 28 instead of Feb 28. Re-run M4 on the
   counterfactual closure date. Sharpe must collapse.
3. **Cross-section permutation**: Within each day, randomly permute the maritime tilt.
   Re-run M4. Sharpe must collapse.

## What I Will NOT Do (anti-overfitting commitments)

- ❌ Look at forward holdout results before locking parameter selections
- ❌ Hand-pick the best mode after the fact
- ❌ Run more than 50 random search iterations on M4 (small sample = small search)
- ❌ Add features after seeing results to chase Sharpe
- ❌ Cherry-pick the best trading-cost assumption (will use 100 bps borrow / 15 bps spread fixed)

## What I WILL Report (regardless of outcome)

- All 6 models' train/test/forward metrics in one table
- Equity curves overlay
- Logic audit memos for each model
- Placebo test results
- Honest characterization: if the null holds, say so plainly
- A "lessons learned" section about why the depletion-clock framing failed earlier
