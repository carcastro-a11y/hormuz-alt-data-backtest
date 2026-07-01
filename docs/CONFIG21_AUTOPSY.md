# Config 21 Autopsy

Config 21 was the best early brute-force result, but it was not a clean proof of a Hormuz strategy.

## What it did well

- Handcrafted signal, not opaque ML.
- Reasonable absolute return and Sharpe.
- Low drawdown in the available window.
- Cross-sectional ranking roughly matched a stress/vulnerability story in some cases.

## What it did poorly

- Rebalanced every 10 trading days, which is slow for a crisis window around ten weeks.
- Had realized net-long exposure despite a dollar-neutral flag.
- Benefited from asymmetry and max-weight clipping.
- Underperformed the benchmark in active-return terms.
- Country logic was mixed: short India made sense, but long Japan/Singapore and short Australia needed explanation.

## Lesson

The next optimizer should not choose a model only because it has a good annualized return. It should ask:

- Did this obey the causal thesis?
- Did it remain neutral after caps?
- Did it actually generate active returns?
- Did it make logical positions?
- Would a nearby family of configs tell the same story?

## Design change

v3 uses logic memos and hard thesis constraints. A candidate can score well quantitatively but still be rejected as a parent if it violates the strategy logic.
