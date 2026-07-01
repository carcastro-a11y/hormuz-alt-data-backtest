# Strait Talk — Model Schematics

ASCII layout briefs for each model architecture. Suitable for feeding to GPT/Claude
image generators or for direct inclusion in a deck. Each model is followed by a
concise writeup describing its mechanism, parameters, and results.

---

## M0 — SPY Benchmark

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   ┌──────────────┐                                                      │
│   │              │                                                      │
│   │  SPY ETF     │                                                      │
│   │  long only   │  ────────────►   100% capital deployed long          │
│   │  buy & hold  │                  No active management                │
│   │              │                                                      │
│   └──────────────┘                                                      │
│                                                                         │
│   Inputs:       None                                                    │
│   Parameters:   None                                                    │
│   Costs:        None applied (benchmark is reference, not traded here)  │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│   Train (289d):  +18.7%  Sharpe  0.90                                   │
│   Test  (44d):   +5.3%   Sharpe  1.95                                   │
│   Fwd   (10d):   +2.6%   Sharpe  5.32                                   │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M0 is the passive benchmark — buy SPY at the start of each window and hold. It carries
no signal, no costs, no rebalancing. It exists to anchor "active return" calculations
for all other models. The fact that SPY made +5.3% during the 44-day crisis test
window is a critical context number: even though the Hormuz situation was the worst
shock in modern chokepoint history, the broader market still rallied because energy
stocks dragged the index up. Any strategy that fails to beat this benchmark hasn't
actually "captured the Hormuz signal" — it has just made money during a bullish window.

---

## M1 — Naive Labels (Binary Long/Short)

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   meta.csv                                                              │
│   ┌─────────────────────┐                                               │
│   │ ticker | role        │                                              │
│   │ SU.TO  | exporter    │ ──┐                                          │
│   │ IOC.NS | importer    │   │                                          │
│   │ TCS.NS | neutral     │   │                                          │
│   └─────────────────────┘   ▼                                           │
│                          ┌─────────────────────────┐                    │
│                          │  IF role == exporter    │                    │
│                          │     w = +0.5 / N_export │                    │
│                          │  IF role == importer    │                    │
│                          │     w = -0.5 / N_import │                    │
│                          │  IF role == neutral     │                    │
│                          │     w = 0               │                    │
│                          └────────────┬────────────┘                    │
│                                       │                                  │
│                                       ▼                                  │
│                          ┌─────────────────────────┐                    │
│                          │  daily rebalance         │                   │
│                          │  apply 15bps + 100bps    │                   │
│                          │  borrow on shorts        │                   │
│                          └────────────┬────────────┘                    │
│                                       │                                  │
│                                       ▼                                  │
│                              strategy returns                            │
│                                                                         │
│   Inputs:       role labels (importer / exporter / neutral)             │
│   Parameters:   ZERO (just allocates equal weight within each side)     │
│   Long names:   26 exporters (oil producers)                            │
│   Short names:  20 importers (refiners, fuel-cost-hurt)                 │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│   Train (289d):  -12.4%  Sharpe -1.10  (importers had a great 2025)    │
│   Test  (44d):   +6.4%   Sharpe  2.09  (thesis kicks in)               │
│   Fwd   (10d):   +1.9%   Sharpe  3.63                                  │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M1 is the simplest possible test of the thesis: long every stock labeled `role=exporter`
(oil producers, integrated majors), short every stock labeled `role=importer` (refiners,
airlines, feedstock chems, container shippers), ignore everything else, equal-weight
each side, rebalance daily. Zero parameters. This model is interesting precisely because
it has nothing to overfit. In the pre-crisis training period it loses money — refiners
had a strong 2025 on cheap feedstock — but the moment the crisis hits, the long-short
spread inverts and the strategy makes +6.4% with Sharpe 2.09, narrowly beating SPY's
crisis Sharpe of 1.95. That M1 works *at all* is the strongest evidence we have for the
thesis. It says the cross-sectional crisis effect was large enough to be visible with
no weighting, no momentum tilt, no maritime data, no anything — just correct labels.

---

## M2 — Oil-Beta Weighted Long-Short

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   meta.csv                                                              │
│   ┌──────────────────────────────┐                                      │
│   │ ticker      | oil_beta        │                                     │
│   │ SU.TO       | +1.0 (producer)│ ──┐                                  │
│   │ RELIANCE.NS | +0.6 (integ)   │   │                                  │
│   │ IOC.NS      | -0.5 (refiner) │   │                                  │
│   │ TCS.NS      |  0.0 (tech)    │   │                                  │
│   └──────────────────────────────┘   ▼                                  │
│                          ┌─────────────────────────────────┐            │
│                          │  IF oil_beta > +0.3              │           │
│                          │     w = oil_beta /Σ(pos) × 0.5  │           │
│                          │  IF oil_beta < -0.2              │           │
│                          │     w = oil_beta /Σ|neg| × 0.5  │           │
│                          │  ELSE w = 0                      │           │
│                          └────────────┬─────────────────────┘            │
│                                       │                                  │
│                                       ▼                                  │
│                          ┌─────────────────────────┐                    │
│                          │  daily rebalance         │                   │
│                          │  apply costs             │                   │
│                          └────────────┬────────────┘                    │
│                                       │                                  │
│                                       ▼                                  │
│                              strategy returns                            │
│                                                                         │
│   Inputs:       oil_beta (continuous, signed -1 to +1)                  │
│   Parameters:   gross=1.0 (1 total parameter)                           │
│   Long names:   26 stocks with oil_beta > 0.3                           │
│   Short names:  20 stocks with oil_beta < -0.2                          │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│   Train (289d):  -12.3%  Sharpe -1.05                                  │
│   Test  (44d):   +7.5%   Sharpe  2.34   ← BEAT SPY by +1.5%            │
│   Fwd   (10d):   +1.8%   Sharpe  3.41                                  │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M2 upgrades M1 by replacing binary labels with continuous `oil_beta` weights. Where M1
treated Suncor (oil_beta = +1.0, pure producer) and Reliance (oil_beta = +0.6, integrated
with refining drag) as identical longs, M2 gives Suncor more weight. Where M1 gave Indian
Oil and a Korean petrochemicals firm identical shorts, M2 weights by their actual
sensitivity. The continuous version captures the gradient that the binary version flattens.
Result: test Sharpe jumps from 2.09 to 2.34, active return vs SPY rises from +0.5% to
+1.5%. This is the cleanest possible improvement: one continuous variable replacing one
discrete one. The gross-exposure parameter is the only knob, set to 1.0 (one dollar long
and one dollar short for every dollar of capital). Daily rebalance, same costs as M1.
M2 is the workhorse — most of the alpha is here, before any momentum or maritime layer.

---

## M3 — Oil-Beta + Brent Momentum Tilt

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   oil_beta weights                  Brent futures                       │
│   ┌──────────────┐                  ┌──────────────────────┐            │
│   │ M2 weights   │                  │ 5-day pct change     │            │
│   │ (long +,     │                  │ rolling 10-day z-norm│            │
│   │  short -)    │                  │ clipped to ±2σ       │            │
│   └──────┬───────┘                  └──────────┬───────────┘            │
│          │                                     │                         │
│          │                                     ▼                         │
│          │                              tilt = ±sign(brent_z)            │
│          │                                     │                         │
│          ▼                                     │                         │
│   ┌─────────────────────────────────────────────────────┐               │
│   │  daily scaling factor = 1.0 + 0.3 × tilt              │              │
│   │  apply to both long and short books                   │              │
│   └─────────────────────┬──────────────────────────────┘                │
│                         │                                                │
│                         ▼                                                │
│             ┌─────────────────────────────┐                              │
│             │  WEEKLY REBALANCE (every 5d) │                             │
│             │  apply costs                 │                             │
│             └─────────────────┬────────────┘                             │
│                               │                                          │
│                               ▼                                          │
│                       strategy returns                                   │
│                                                                         │
│   Inputs:       oil_beta + Brent close price                            │
│   Parameters:   gross=1.0, brent_window=5, tilt_scale=0.3, rebal=5d     │
│                 (4 parameters, all conservative defaults)               │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│   Train (289d):  -11.4%  Sharpe -0.93                                  │
│   Test  (44d):   +10.8%  Sharpe  2.36  ← WINNER: IR vs SPY = 0.95      │
│   Fwd   (10d):   +0.3%   Sharpe  0.60  ← edge dissipates                │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M3 layers a Brent momentum tilt on top of M2's oil_beta weights. The intuition: when
Brent is rallying hard (positive 5-day momentum), the long oil-producer / short
oil-importer trade is *more* favorable, so we tilt weights up by 30%. When Brent is
falling, we tilt down. The tilt is symmetric — long and short books scale together —
which preserves dollar neutrality. We move from daily rebalance (M2) to weekly (M3)
to control turnover; the Brent momentum signal doesn't change fast enough to need
daily reaction. **M3 is the headline winner.** Test return +10.8%, test Sharpe 2.36,
information ratio vs SPY = 0.95 — the highest of any model. Active return is +4.6%,
which is real money. In the forward window the edge collapses (Sharpe 0.60), which is
expected: by May, the market has fully priced the crisis and the cross-sectional spread
has tightened. The dissipation of the edge is itself informative — it tells us this
isn't a permanent factor, it's a crisis-specific opportunity.

---

## M4 — M3 + Maritime PortWatch Tilt

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   oil_beta weights        Brent momentum         PortWatch transit_gap  │
│   ┌──────────────┐        ┌──────────────┐       ┌──────────────────┐  │
│   │ M2 weights   │        │ 5-day pct chg │      │ daily transit %  │  │
│   │              │        │ z-norm        │      │ deviation from   │  │
│   │              │        │ clipped ±2σ   │      │ baseline mean    │  │
│   └──────┬───────┘        └──────┬───────┘       └────────┬─────────┘  │
│          │                       │                          │            │
│          │                       │                          ▼            │
│          │                       │                  20-day z-norm        │
│          │                       │                  flipped sign         │
│          │                       │                          │            │
│          │                       ▼                          ▼            │
│          │              ┌─────────────────────────────────────────────┐ │
│          │              │  combined = 0.5×brent_tilt + 0.5×maritime  │ │
│          │              └────────────────────┬────────────────────────┘ │
│          │                                   │                           │
│          ▼                                   ▼                           │
│   ┌─────────────────────────────────────────────────────┐               │
│   │  scaling factor = 1.0 + 0.3 × combined_tilt          │               │
│   │  apply to both long and short books                   │              │
│   └─────────────────────┬──────────────────────────────┘                │
│                         │                                                │
│                         ▼                                                │
│             ┌─────────────────────────────┐                              │
│             │  WEEKLY REBALANCE (every 5d) │                             │
│             └─────────────────┬────────────┘                             │
│                               │                                          │
│                               ▼                                          │
│                       strategy returns                                   │
│                                                                         │
│   Inputs:       oil_beta + Brent + PortWatch transit_gap                │
│   Parameters:   M3's 4 params + maritime weight (5 params)              │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│   Train (289d):  -9.9%   Sharpe -0.80                                  │
│   Test  (44d):   +6.3%   Sharpe  1.54  ← WORSE than M3 (H1 rejected)   │
│   Fwd   (10d):   +1.3%   Sharpe  2.11                                  │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M4 is the crucial test of the project's central hypothesis: does maritime physical-flow
data add predictive value beyond price-based features? M4 takes M3 unchanged and adds
one more tilt term — the daily PortWatch transit_gap (% deviation of vessel transits
from baseline). When transit_gap is more negative (fewer vessels = more disruption),
the maritime tilt is positive (pro-exporter). Combined 50/50 with the Brent momentum
tilt, the effect should be to amplify the cross-sectional bet during physical disruption
windows. **It doesn't work.** Test Sharpe drops from M3's 2.36 to 1.54. Information
ratio drops from 0.95 to 0.22. Active return drops from +4.6% to +0.3%. Every metric
moves in the wrong direction. The pre-registered success criterion for H1 (M4 beats M3
on Sharpe by 0.3 AND IR by 0.5) is failed on both counts. The most likely explanation
is informational: by the time we observe a transit_gap in PortWatch's daily feed,
Brent futures have already priced the same information. The maritime tilt is then noise
on top of a working signal, which dilutes the alpha.

---

## M5 — V2 Depletion-Clock Default (the Previous Approach)

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   Multiple physical-stress panels (8 of them):                          │
│                                                                         │
│   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐                │
│   │ depletion    │   │ landed cost  │   │ congestion   │                │
│   │ clock        │   │ proxy        │   │              │                │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘                │
│          │                  │                  │                         │
│   ┌──────┴───────┐   ┌──────┴───────┐   ┌──────┴───────┐                │
│   │ Brent-WTI    │   │ FX pressure  │   │ CPI pressure │                │
│   │ spread       │   │              │   │              │                │
│   └──────┬───────┘   └──────┬───────┘   └──────┬───────┘                │
│          │                  │                  │                         │
│   ┌──────┴───────┐   ┌──────┴───────┐                                   │
│   │ incident     │   │ sentiment    │                                   │
│   │ dummy        │   │ relief       │                                   │
│   └──────┬───────┘   └──────┬───────┘                                   │
│          │                  │                                            │
│          ▼                  ▼                                            │
│   ┌─────────────────────────────────────────────────────┐               │
│   │ Linear combination with weights w_*                  │              │
│   │ Multiply by sign vector (crisis_beta_sign)           │              │
│   │ exporter_flip × oil_beta_overlay × asset_momentum    │              │
│   │ Cross-sectional z-score                              │              │
│   └─────────────────────┬──────────────────────────────┘                │
│                         │                                                │
│                         ▼                                                │
│             ┌─────────────────────────────┐                              │
│             │ country_neutral_rank        │                              │
│             │ portfolio construction       │                             │
│             │ true dollar-neutrality       │                             │
│             └─────────────────┬────────────┘                             │
│                               │                                          │
│                               ▼                                          │
│                       strategy returns                                   │
│                                                                         │
│   Inputs:       Everything except the kitchen sink                      │
│   Parameters:   ~20 (many at v2 defaults from prior optimization)       │
│                                                                         │
│   ─────────────────────────────────────────────────────────────────    │
│   Train (289d):  -12.1%  Sharpe -2.19                                  │
│   Test  (44d):   -3.5%   Sharpe -2.60  ← ACTIVELY HARMFUL              │
│   Fwd   (10d):   +2.0%   Sharpe  6.77  ← lucky in tiny window           │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M5 is the inheritance from the previous bots — the V2 handcrafted "depletion-clock"
signal that the earlier iterations chased. It combines eight feature panels (depletion
clock, landed cost, congestion, Brent-WTI spread, FX pressure, CPI pressure, incident
dummies, sentiment relief) via learned weights and applies a sign-flip overlay based on
each ticker's role and oil_beta. Run with v2 defaults on the corrected sleeve universe,
**it lost 3.5% in the crisis test window with Sharpe −2.60**. The forward window's
+2.0% / Sharpe 6.77 is misleading — it's a 10-day blip during a market rebound, not
genuine generalization. The structural failure modes are documented in the process
schematics: the depletion-clock formula assigns near-zero stress to non-Hormuz oil
exporters and then exporter-flips them into the loser bucket, systematically shorting
Suncor and Canadian Natural Resources (both up 6-21% in the crisis). M5's presence in
the comparison is essential — it shows that "more features" is not "more alpha," and
that a complex signal can amplify a simple labeling mistake into a structural failure.

---

## M6 — Iter 17, the Genuine Survivor (Bonus)

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   This is M3's architecture, but with parameters discovered by          │
│   logic-guided search that survived the forward holdout test:           │
│                                                                         │
│   ┌──────────────────────────────────────────────────────────────┐    │
│   │  brent_window     = 11   (slower than M3's 5)                 │    │
│   │  brent_tilt_scale = 0.55 (larger than M3's 0.3)               │    │
│   │  rebal_every      = 4    (slightly faster than M3's 5)        │    │
│   │  gross            = 0.97 (slightly less leverage)             │    │
│   │  threshold_pos    = 0.62 (more selective on longs)            │    │
│   │  threshold_neg    = -0.38 (more selective on shorts)          │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                                                                         │
│   Same architecture as M3:                                              │
│   oil_beta weights × (1.0 + tilt_scale × brent_momentum_z)              │
│   ────────────────────────────────────────────────────                 │
│                                                                         │
│   Test  (44d):   +18.3%  Sharpe  3.40  ← Test alpha is real            │
│   Fwd   (10d):   +0.4%   Sharpe  0.71  ← Survives forward window       │
│                                                                         │
│   Of the 48 logic-guided configs evaluated, only 8 generalized like     │
│   this. The other 40 were classic test-window snipes (high test Sharpe, │
│   negative forward Sharpe).                                             │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M6 isn't a separate architecture — it's M3 with parameters that the logic-guided search
discovered AND that survived the forward holdout test. The pattern is interesting: a
slower Brent momentum window (11 days vs M3's 5), a larger tilt scale (0.55 vs 0.3), and
more selective long/short thresholds. The intuition is that the slower momentum is less
prone to whipsaw noise, the larger tilt extracts more from each conviction signal, and
the tighter thresholds concentrate exposure on the cleanest oil-beta names. **Test return
+18.3% with Sharpe 3.40 is genuinely impressive, but the headline you should pay
attention to is the forward Sharpe of +0.71** — that's the only model parameter combo
that both crushed the test window AND held up out of sample. 40 of the 48 logic-guided
configs failed this second test (high test Sharpe, negative forward Sharpe). M6 is what
"the right answer" looks like when the search procedure is doing its job, but it's a
post-hoc identification — meaning it's at risk of being noise. The defensible claim
isn't "M6 is the strategy"; it's "M6 is a credible candidate that survived two
independent windows and is worth testing on more data."

---

## M7 — Iter 39, the Overfit Champion (Anti-Pattern)

```
┌────────────────────────────────────────────────────────────────────────┐
│                                                                         │
│   Same M3 architecture, parameters discovered by logic-guided search    │
│   that maximized test Sharpe without forward-window awareness:          │
│                                                                         │
│   ┌──────────────────────────────────────────────────────────────┐    │
│   │  brent_window     = 9                                          │    │
│   │  brent_tilt_scale = 0.60 (MAX allowed)                         │    │
│   │  rebal_every      = 3                                          │    │
│   │  gross            = 0.93                                       │    │
│   │  threshold_pos    = 0.60                                       │    │
│   │  threshold_neg    = -0.41                                      │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                                                                         │
│   Test  (44d):   +24.7%  Sharpe  4.51  ← Highest in entire search       │
│   Fwd   (10d):   -2.4%   Sharpe -3.40  ← Catastrophic collapse          │
│                                                                         │
│   Logic audit score: 110 (passed all hard rules)                        │
│   Hard fail flag:    False                                              │
│                                                                         │
│   ──────────────────────────────────────────────────────────────       │
│                                                                         │
│   THIS IS WHAT THE V3 LOGIC-GUIDED SCORE PICKED AS "BEST".              │
│                                                                         │
│   The audit caught no pathology because the pathology isn't in the      │
│   config — it's in the relationship between two windows that the audit  │
│   never compared. The forward holdout caught it.                        │
│                                                                         │
└────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M7 is the educational counter-example. By every metric the logic-guided search optimized
for, M7 is the best config of the 48 tried: highest test Sharpe (4.51), highest test
total return (+24.7%), highest logic_guided_score (110, fully audit-approved). And yet in
the forward holdout it lost 2.4% with Sharpe −3.40. The chart shows it climbing through
the test window like a rocket, then falling off a cliff the moment the holdout window
begins. **The audit caught no pathology because the pathology isn't visible in the
configuration**: there's no concentration spike, no slow rebalance, no leverage blowup.
The structure is identical to M6 and M3. The pathology is *in the data relationship* —
M7's parameters happened to align with specific test-window patterns that don't persist.
The only thing that catches this is a forward holdout that vetoes any config that
doesn't generalize. **This is the most important methodological finding of the project**:
logic-governed search is necessary but not sufficient; you must reserve a forward window
as an unconditional veto, and pick on the WORSE of test and forward, not on test alone.

---

## Comparative Summary (All Models)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│              Test (44d)              Forward (10d)             Active        │
│  Model       Return  Sharpe  IR     Return  Sharpe     vs SPY (test)        │
│  ──────────────────────────────────────────────────────────────────────    │
│  M0 SPY      +5.3%   1.95    -      +2.6%   5.32       baseline             │
│  M1 labels   +6.4%   2.09    0.24   +1.9%   3.63       +0.5%                │
│  M2 oil_beta +7.5%   2.34    0.46   +1.8%   3.41       +1.5%                │
│  M3 +Brent   +10.8%  2.36    0.95   +0.3%   0.60       +4.6%  ← winner      │
│  M4 +marine  +6.3%   1.54    0.22   +1.3%   2.11       +0.3%  ← H1 fail     │
│  M5 v2       -3.5%   -2.60   -3.03  +2.0%   6.77       -8.8%  ← harmful     │
│  M6 iter17   +18.3%  3.40    2.03   +0.4%   0.71       +11.8% ← survivor    │
│  M7 iter39   +24.7%  4.51    2.92   -2.4%   -3.40      +17.9% ← overfit     │
│                                                                             │
│  Pre-registered H1 (maritime > price-only): M4 sh 1.54 < M3 sh 2.36 → FAIL  │
│  Pre-registered H0 (labels alone work):     M2 sh 2.34 > SPY 1.95 → SUPPORTED│
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
The full comparison tells a clean story. M0 and M5 anchor the extremes: passive SPY
(positive but boring) and the previous depletion-clock signal (actively harmful).
Between them, the simple thesis builds up cleanly: M1 (just labels) gets you to 6.4%,
M2 (oil_beta weighting) to 7.5%, M3 (+ Brent momentum) to 10.8%. Each step adds
measurable alpha. Then M4 *removes* alpha by layering maritime data on top — the
pre-registered failure mode. M6 and M7 are bonus models from the logic-guided search:
both look great in the test window, but only M6 survives the forward holdout. The
overall pattern is: simple labels + Brent momentum is the winning architecture; complex
physical signals don't help; the forward window catches what logic audits don't.
