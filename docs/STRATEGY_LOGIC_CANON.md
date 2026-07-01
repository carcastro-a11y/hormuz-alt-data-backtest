# Strategy Logic Canon

This document is the doctrine the search loop should obey unless evidence forces revision.

## Core hypothesis

A Strait of Hormuz disruption should create relative performance differences through oil access, shipping disruption, refining exposure, FX pressure, energy input costs, and expectations of de-escalation or protection.

The goal is not simply “make money during a crisis.” The goal is to test whether Hormuz/oil/shipping exposure explains relative returns better than broad market drift.

## Why the previous optimizer was dangerous

A pure optimizer will find whatever path maximizes the objective. It does not know the difference between:

- a real Hormuz mechanism
- accidental net-long equity exposure
- local ETF drift
- a benchmark rally
- a weird ticker artifact
- a one-window overfit

Config 21 was useful because it showed this danger clearly.

## Hard invariants

### 1. Crisis-scale rebalancing

The crisis window is short. Initial search should stay in the 1-10 trading-day range. If the best model hits 10 days, test 1-10 densely before expanding outward.

### 2. True neutrality after caps

Dollar neutrality must be enforced after max-weight clipping. If caps break neutrality, re-normalize long and short books separately.

### 3. Active performance matters

A model that makes money but loses to the benchmark is not automatically useful. It may be a leveraged equity fund wearing a Hormuz costume.

### 4. No signal, no trade

Rank tie behavior should not create arbitrary positions. Low-confidence or low-dispersion days should go to cash or reduce gross exposure.

### 5. Prefer sleeve-aware tests

The cleanest question is often within-country:

> Are oil-exposed assets behaving differently from non-oil-exposed assets in the same country?

This reduces country beta and makes the thesis more testable.

### 6. Do not let momentum eat the thesis

Asset momentum can be useful as a timing or resilience overlay, but it should not dominate landed-cost, congestion, incident, and oil-stress features unless the memo explicitly argues why the shock is being priced through momentum.

## Good signs

- Positive active return in training.
- Diagnostic test does not immediately invert.
- Similar logic appears across multiple nearby configs.
- Positions make qualitative sense.
- Strategy survives increased costs and lower gross exposure.
- Similar results appear in sleeve-pair and country-neutral variants.

## Bad signs

- One isolated high-scoring config with no nearby relatives.
- Large net-long exposure.
- High concentration.
- Strong absolute return with weak active return.
- Long/short choices that contradict oil logic without a memo.
- Best parameter lands on a search boundary repeatedly.
- Strategy only wins during one tiny return burst.

## Thesis-revision triggers

Revise the logic only when a weird result survives at least one of these checks:

- Neighboring configs with similar causal story also work.
- The position logic can be explained by exposure metadata.
- The result survives true neutrality and cost stress.
- It works in both country-neutral and sleeve-pair versions.
- It persists in forward data after the selection window.
