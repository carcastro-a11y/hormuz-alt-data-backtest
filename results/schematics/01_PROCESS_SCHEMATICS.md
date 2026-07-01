# Strait Talk — Process Schematics

ASCII layout briefs for the iterative research processes. Each schematic is designed
to be fed into an image generator (GPT, Claude artifacts, Mermaid, etc) as a layout
specification. The boxes are NODES and the arrows are EDGES. A short writeup follows
each schematic.

---

## Schematic 1: The Overall Research Arc (V0 → V1 → V2 → V3 → Final)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│  V0: NAIVE PARAMETER SEARCH                  V1: LOGIC-GUIDED SEARCH        │
│  ┌──────────────────────────┐                ┌──────────────────────────┐   │
│  │  random_search(n=200)    │   "still       │  hard rules + soft       │   │
│  │  on full 335-day window  │   overfits"    │  priors + thesis audit   │   │
│  │                          │ ────────────>  │                          │   │
│  │  Result: Sharpe 14       │                │  Result: Sharpe 4.5 in   │   │
│  │  (cartoon, in-sample)    │                │  test, -3.4 in fwd       │   │
│  └──────────────────────────┘                │  (still overfits!)       │   │
│                                              └──────────────────────────┘   │
│                                                          │                  │
│                                                          ▼                  │
│  V3: NESTED MODEL COMPARISON                 V2: DIAGNOSIS                  │
│  ┌──────────────────────────┐                ┌──────────────────────────┐   │
│  │  M0 SPY    M1 labels     │                │  Why does v2 lose?       │   │
│  │  M2 oil_beta             │  <───────────  │  → sign inversion        │   │
│  │  M3 +Brent_mom           │   "labels      │  → refiner mislabeling   │   │
│  │  M4 +maritime            │   alone work"  │  → small test window     │   │
│  │  M5 v2 depletion         │                │                          │   │
│  └──────────────────────────┘                └──────────────────────────┘   │
│                │                                                            │
│                ▼                                                            │
│  FINAL: PLACEBO + FORWARD HOLDOUT                                           │
│  ┌────────────────────────────────────────────────────────────────────┐    │
│  │  ✓ M3 wins test (+10.8%, Sharpe 2.36)                               │    │
│  │  ✗ M4 fails (H1 rejected)                                           │    │
│  │  ✗ M5 v2 actively harmful (-3.5%)                                   │    │
│  │  ✓ Label-shuffle placebo: only 13% of permutations beat real        │    │
│  │  ✓ Date-shift placebo: model fails outside crisis window            │    │
│  │  ⚠ 79% of logic-guided configs still overfit the test window        │    │
│  └────────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
The project went through four versions. **V0** was naive random search over the full
335-day window — it produced cartoon Sharpes (14+) by snipping a 180-day crisis slice
and pretending the result was robust. **V1** added a logic-guided audit layer with
hard rules (net exposure caps, rebalance frequency limits, concentration thresholds)
and soft thesis priors. This was a real improvement: it correctly rejected the most
pathological configs. But it still overfit the 44-day test window because the audit
only catches *configurational* pathologies, not test-window sniping. **V2** was a
diagnosis phase: we discovered that the depletion-clock signal predicted Atlantic Basin
oil exporters as *losers* (sign-inversion through near-zero Hormuz exposure × exporter
flip), and that refiners had been mislabeled as oil-beneficiaries when they're actually
margin-squeeze losers. **V3** rebuilt the experiment as a pre-registered nested model
comparison: M0 (SPY) → M1 (binary labels) → M2 (oil_beta weighted) → M3 (+Brent
momentum) → M4 (+maritime tilt) → M5 (v2 depletion). Same backtest engine, same costs,
only the signal varies. The **final phase** added placebo tests (label-shuffle, date-shift)
and a 10-day forward holdout. The forward window is what catches the test-window overfit
that even logic-guided search misses.

---

## Schematic 2: The "Logic Iterator" — V3 Logic-Guided Search Loop

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│                       LOGIC-GUIDED SEARCH LOOP                              │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  PARENT POOL                                                       │    │
│   │  Top 30 logic-approved configs ranked by logic_guided_score        │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│            ┌───────────────────┴───────────────────┐                       │
│            │ explore_rate=0.35                     │                       │
│            ▼                                       ▼                       │
│   ┌──────────────────┐                  ┌──────────────────┐               │
│   │  FRESH RANDOM    │                  │  MUTATE PARENT   │               │
│   │  draw from full  │                  │  ±0.22 jitter on │               │
│   │  search space    │                  │  numeric params  │               │
│   └────────┬─────────┘                  └────────┬─────────┘               │
│            │                                     │                          │
│            └─────────────┬───────────────────────┘                          │
│                          │                                                  │
│                          ▼                                                  │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  EVALUATE CONFIG                                                   │    │
│   │  build_signal → run_backtest → compute_metrics                    │    │
│   │  Output: train+test sharpe, return, drawdown, turnover, exposure  │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  LOGIC AUDIT                                                       │    │
│   │                                                                    │    │
│   │  HARD RULES (any failure → hard_fail flag, score -100)             │    │
│   │   • net exposure < 0.05                                            │    │
│   │   • rebalance ≤ 10 days                                            │    │
│   │   • concentration HHI < 0.22                                       │    │
│   │   • active days ≥ 20%                                              │    │
│   │                                                                    │    │
│   │  SOFT PRIORS (bonus/penalty to logic_score)                        │    │
│   │   • preferred modes: country_neutral, sleeve_pair, hybrid          │    │
│   │   • physical signal mass > 0.75                                    │    │
│   │   • turnover ≤ 0.65                                                │    │
│   │   • total cost ≤ 0.08                                              │    │
│   │   • train/test Sharpe sign agreement                               │    │
│   │   • train_active_return > -0.03                                    │    │
│   │                                                                    │    │
│   │  Outputs: logic_score, thesis_alignment, logic_guided_score        │    │
│   │           strengths, warnings, flags, next_directions              │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  WRITE LOGIC MEMO                                                  │    │
│   │  Markdown with causal story, metrics, strengths, flags, next      │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  UPDATE BEST + PARENT POOL                                         │    │
│   │  IF logic_guided_score > best AND NOT hard_fail → new best        │    │
│   │  Add to checkpoint, re-rank parents                                │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                └──── loop back ───────┐                    │
│                                                       │                    │
│   ┌──────────────────────────────────────────────────▼─────────────┐    │
│   │  NEXT ITERATION                                                   │    │
│   └────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
The V3 logic iterator was designed to translate the spirit of "don't break logic unless
something seems wrong" into an executable search. Each iteration starts by sampling a
parent from the top-30 logic-approved configs (with `explore_rate=0.35` triggering fresh
random samples instead). Mutation applies small jitters to numeric parameters; categorical
choices mostly stick. The candidate is then backtested and submitted to a two-tier audit:
**hard rules** that flag any structural pathology (large net exposure, slow rebalance,
high concentration, too many cash days) and **soft priors** that nudge the score toward
thesis-aligned architectures (country-neutral modes, physical-signal mass, sign agreement
between train and test). A markdown logic memo is written for each candidate explaining
its causal story, metrics, and what to try next. If a candidate beats the current best
and isn't hard-failed, it joins the parent pool. **What we learned**: this catches
configurational pathologies cleanly (no high-leverage chandeliers slipped through), but
it does NOT prevent small-window overfitting. 79% of logic-passing configs had test
Sharpe > 3 with negative forward Sharpe — the audit can't see that pathology because it
only looks at the configuration, not at the structural relationship between test and
unseen-future windows. The fix isn't more rules; it's making the forward window a true
veto.

---

## Schematic 3: The Pre-Registered Nested Model Comparison

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│              PROTOCOL LOCKED BEFORE ANY OUT-OF-SAMPLE EVAL                  │
│                                                                             │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  DATA WINDOW                                                       │    │
│   │  Jan 2025 ───── Feb 27 2026  │ Mar 2 ─── May 1 │ May 4 ─ May 15   │    │
│   │  TRAIN (289 days)            │ TEST (44 days)  │ FWD (10 days)    │    │
│   │  pre-crisis calibration      │ crisis test     │ TRUE HOLDOUT     │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  6 MODELS, NESTED COMPLEXITY                                       │    │
│   │  Same portfolio rules, same backtest, only signal varies           │    │
│   │                                                                    │    │
│   │  M0  SPY benchmark                              [zero params]      │    │
│   │       ↓                                                            │    │
│   │  M1  long exporters / short importers, equal-weight  [zero params] │    │
│   │       ↓ + oil_beta weighting                                       │    │
│   │  M2  oil_beta-weighted long-short              [1 param: gross]    │    │
│   │       ↓ + Brent momentum tilt                                      │    │
│   │  M3  M2 + 5-day Brent momentum tilt            [2 params]          │    │
│   │       ↓ + maritime transit_gap tilt                                │    │
│   │  M4  M3 + PortWatch transit_gap tilt           [3 params]          │    │
│   │       ↓ (different architecture)                                   │    │
│   │  M5  v2 full depletion-clock signal             [many, default]    │    │
│   │                                                                    │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  EVALUATE EACH MODEL ON EACH WINDOW                                │    │
│   │  Metrics: return, Sharpe, MDD, hit rate, active return, IR         │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  PLACEBO TESTS (n=200 + 4 date shifts)                             │    │
│   │  Shuffle role labels → does M2 collapse? (yes, mostly)             │    │
│   │  Shift "crisis date" → does M2 still work? (no, fails)             │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  PRE-REGISTERED VERDICT                                            │    │
│   │  H1 (maritime adds value) passes ONLY IF                           │    │
│   │     M4 test Sharpe > M3 + 0.3  AND                                 │    │
│   │     M4 fwd Sharpe > M3  AND                                        │    │
│   │     M4 IR vs M3 > 0.5                                              │    │
│   │  Otherwise: report null finding                                    │    │
│   └────────────────────────────────────────────────────────────────────┘    │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
The nested-model comparison is the heart of the V3 contribution. Before any out-of-sample
evaluation, we locked the data split (train ends Feb 27, test runs Mar 2 to May 1, forward
holdout May 4 to May 15) and the six model architectures. Each model uses the same
portfolio construction, the same backtest engine, the same cost assumptions (15bp spread,
100bp annualized borrow on shorts). Only the signal varies, and the signals are **nested
in complexity**: M0 has zero parameters, M1 adds binary labels, M2 adds continuous
oil_beta weighting, M3 layers a Brent momentum tilt, M4 layers a PortWatch transit_gap
tilt, M5 is the prior v2 architecture at defaults. This nesting lets us read off the
marginal contribution of each feature. Placebo tests follow the same protocol: shuffle
the role labels 200 times and ask how often a random labeling beats the real model
(answer: 13% — suggestive, not significant at 5%); shift the "crisis date" to four
counterfactual windows and ask whether the model "works" elsewhere (answer: no, it
specifically catches the crisis). The pre-registered success criteria for H1 require M4
to clear all three thresholds. None were met. We report the null cleanly.

---

## Schematic 4: The Sign-Inversion Diagnostic

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│            WHY THE V2 DEPLETION-CLOCK SIGNAL FAILED                         │
│                                                                             │
│   Original formula:                                                         │
│   ┌──────────────────────────────────────────────────────────────────┐    │
│   │  landed_stress  ∝  hormuz_share  ×  oil_import_dependence  ×     │    │
│   │                  × (brent_wti + congestion + depletion)            │    │
│   └────────────────────────────┬─────────────────────────────────────┘    │
│                                │                                            │
│                                ▼                                            │
│        Atlantic Basin oil producer (e.g. Suncor)                            │
│        hormuz_share = 0.05, oil_import_dep = 0.15                           │
│                                │                                            │
│                                ▼                                            │
│        landed_stress ≈ 0.0075 × (positive crisis terms) = NEAR ZERO         │
│                                │                                            │
│                                ▼                                            │
│        exporter_flip multiplies by -1                                       │
│                                │                                            │
│                                ▼                                            │
│        FINAL SIGNAL = small POSITIVE (predicted as LOSER)                   │
│                                │                                            │
│                                ▼                                            │
│        BUT ACTUAL: Suncor +21% in crisis (a WINNER)                         │
│                                                                             │
│        Result: model systematically shorts the biggest winners              │
│                                                                             │
│   ─────────────────────────────────────────────────────────────────────    │
│                                                                             │
│            WHY: the formula has NO mechanism for "high Brent benefits       │
│            ALL oil producers, regardless of Hormuz exposure"                │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
The most consequential bug was a structural mismatch between the depletion-clock formula
and the actual crisis mechanism. The formula assumed all oil-related impact flowed through
Hormuz: stress = hormuz_share × oil_import_dependence × physical_stress_terms. For
importer-heavy countries this works fine (Japan, India, Singapore have high hormuz_share
and high import dependence). But for Atlantic Basin oil EXPORTERS — Canadian producers,
Brazilian Petrobras, UK North Sea operators — hormuz_share is near zero (0.05) because
their crude doesn't transit Hormuz. The formula gives them near-zero stress. Then the
exporter_flip multiplies their (near-zero) signal by −1, leaving them with a small
positive signal that the cross-sectional z-score amplifies into "predicted loser." Result:
the model systematically shorted Suncor (+21% in crisis), Canadian Natural Resources
(+8.7%), and Tourmaline Oil (+6.6%) — the biggest winners of the entire event. **The fix
isn't a parameter tweak; it's recognizing that the depletion-clock framing has no
mechanism for "high Brent benefits all oil producers regardless of where their crude
flows."** That mechanism lives in `oil_beta_overlay`, which was off by default. The
cleaner solution we ended up using is M2's direct oil_beta weighting, which captures the
"high Brent helps producers, hurts refiners" relationship in one step.

---

## Schematic 5: The Refiner Relabeling Pass

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│            ORIGINAL UNIVERSE (FROM PREVIOUS BOTS)                           │
│  ┌──────────────────────────────────────────────────────────────────┐     │
│  │  All "oil_exposed" stocks given role=exporter or role=neutral     │     │
│  │  Reasoning: "they have oil exposure → they benefit"                │     │
│  └────────────────────────────┬─────────────────────────────────────┘     │
│                               │                                             │
│                               ▼                                             │
│  Indian Oil (IOC.NS)        role=neutral, oil_beta=-0.3                     │
│  Bharat Petroleum (BPCL)    role=neutral, oil_beta=-0.3                     │
│  S-Oil Korea (010950.KS)    role=neutral, oil_beta=-0.4                     │
│  ENEOS Japan (5020.T)       role=neutral, oil_beta=-0.4                     │
│  BASF Germany (BAS.DE)      role=exporter (!), oil_beta=-0.3                │
│  Lufthansa (LHA.DE)         role=exporter (!), oil_beta=-0.5                │
│                                                                             │
│  Actual crisis returns:                                                     │
│  IOC: -19.6%  BPCL: -20.4%  BASF: -8%  Lufthansa: -7%                       │
│                                                                             │
│  Model prediction with original labels: "these benefit"                     │
│  Reality: these were among the biggest losers                               │
│                                                                             │
│  ─────────────────────────────────────────────────────────────────────     │
│                                                                             │
│            CORRECTED UNIVERSE (V3 RELABELING)                               │
│  ┌──────────────────────────────────────────────────────────────────┐     │
│  │  Distinguish: "has oil exposure" ≠ "benefits from high oil"        │     │
│  │  Refiner = oil_exposed + role=importer  (margin squeezed)          │     │
│  │  Producer = oil_exposed + role=exporter (output revenue rises)     │     │
│  └────────────────────────────┬─────────────────────────────────────┘     │
│                               │                                             │
│                               ▼                                             │
│  After fix:                                                                 │
│  Indian refiners:    role=importer, oil_beta=-0.5, crisis_beta_sign=+1      │
│  Korean refiners:    role=importer, oil_beta=-0.5, crisis_beta_sign=+1      │
│  Japanese refiners:  role=importer, oil_beta=-0.5, crisis_beta_sign=+1      │
│  German chems:       role=importer, oil_beta=-0.5, crisis_beta_sign=+1      │
│  Lufthansa:          role=importer, oil_beta=-0.5, crisis_beta_sign=+1      │
│                                                                             │
│  Result: ground-truth role/return table now shows +14% spread:              │
│    exporters: +7.7%  |  importers: -6.4%  |  neutrals: -2.6%                │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
The original sleeve universe conflated *having oil exposure* with *benefiting from high
oil prices*. A refinery has massive oil exposure — but it's *hurt* by high crude because
its input costs spike faster than it can pass through to gasoline buyers. The same logic
applies to airlines (fuel costs), feedstock-intensive chemicals (BASF, Covestro), and
container shippers (bunker fuel). All of these were labeled as "exporters" or "neutrals"
in the original meta. The relabeling pass moved 18 tickers to `role=importer` with
negative `oil_beta`. After this fix, the ground-truth diagnostic — just averaging crisis
returns by role — showed a clean +14% spread: exporters at +7.7%, importers at −6.4%,
neutrals at −2.6%. That spread is the entire alpha of the project. **The labeling work is
itself a contribution**: any future Strait Talk iteration should start from this
corrected meta, because complex signals amplify simple labeling errors and a refiner
mislabeled as a producer drags an otherwise-correct model into negative territory.

---

## Schematic 6: Why Maritime Tilt Failed (M3 → M4 Comparison)

```
┌────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│            M3 (Brent momentum tilt)        M4 (M3 + maritime tilt)          │
│                                                                             │
│   Brent momentum                            Brent momentum                  │
│   ┌─────────────────┐                       ┌─────────────────┐             │
│   │ 5-day pct chg   │                       │ 5-day pct chg   │             │
│   │ z-scored        │                       │ z-scored        │             │
│   └───────┬─────────┘                       └────────┬────────┘             │
│           │                                          │                       │
│           │                                          │                       │
│           │                       PortWatch          │                       │
│           │                       transit_gap        │                       │
│           │                       ┌─────────────────┐│                       │
│           │                       │ 20-day z-score  ││                       │
│           │                       │ flipped sign    ││                       │
│           │                       └────────┬────────┘│                       │
│           │                                │         │                       │
│           │                                ▼         ▼                       │
│           │                       0.5 × maritime + 0.5 × brent_mom           │
│           ▼                                          │                       │
│   tilt scale ±0.3                                    ▼                       │
│           │                                  tilt scale ±0.3                 │
│           ▼                                          │                       │
│   apply to oil_beta weights                          ▼                       │
│           │                                  apply to oil_beta weights       │
│           ▼                                          │                       │
│   weekly rebalance                                   ▼                       │
│           │                                  weekly rebalance                │
│           ▼                                          │                       │
│   TEST: +10.8% Sharpe 2.36 ✓                         ▼                       │
│   IR vs SPY = 0.95                          TEST: +6.3% Sharpe 1.54 ✗        │
│                                             IR vs SPY = 0.22                 │
│                                                                             │
│   ──────────────────────────────────────────────────────────────────       │
│                                                                             │
│   The maritime signal was supposed to ADD signal. Instead it DILUTED        │
│   the working Brent momentum signal with noise that didn't carry            │
│   independent information beyond what was already in Brent prices.          │
│                                                                             │
└────────────────────────────────────────────────────────────────────────────┘
```

### Writeup
M3 and M4 are identical except M4 averages the Brent momentum tilt with a PortWatch
maritime tilt. M3 took +10.8% in the crisis with Sharpe 2.36 and IR 0.95 against SPY.
M4 — *adding* what should have been useful information — collapsed to +6.3% with Sharpe
1.54 and IR 0.22. The pre-registered success criterion for H1 was that M4 needed to beat
M3 on Sharpe by +0.3 AND on IR by +0.5. M4 failed both by going *backwards*. The likely
explanation: Brent futures already price the maritime disruption faster than equities do.
By the time we observe a `transit_gap` in PortWatch's daily ArcGIS feed, the same
information is already in Brent's spot price, which M3 captures via the momentum tilt.
Adding the maritime tilt is then *adding noise to a working signal*. This isn't a failure
of maritime data in general — it's a failure of this *resolution* of maritime data at
*this* sample size. With sector-specific physical data (refinery utilization by region,
tanker route bookings, regional inventory drawdowns) the story might change. With 44 test
days and a single daily chokepoint count, it doesn't.
