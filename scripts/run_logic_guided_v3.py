from __future__ import annotations

"""
Hormuz Logic-Guided Strategy Search v3
======================================

This runner wraps the v2 architecture search but changes the philosophy:
quantitative metrics are evidence, not the sovereign. Every candidate config is
paired with a small logic memo that asks:

1. What causal story is this config testing?
2. Did the portfolio obey the thesis and constraints?
3. Did performance come from robust active behavior or accidental market beta?
4. What should the next search direction be?

Run from the project root (hormuz-alt-data-backtest/). Both this file and
run_overnight_v2.py live in scripts/.

Example:
python scripts/run_logic_guided_v3.py \
  --input-dir data \
  --out-dir results \
  --test-start 2026-05-01 \
  --n-iter 3000 \
  --checkpoint-every 1 \
  --memo-every 1
"""

import argparse
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from hormuz_lab import BacktestParams, load_bundle_from_csv_dir, make_synthetic_hormuz_data
    from run_overnight_v2 import (
        V2Config,
        V2PortfolioParams,
        V2SignalParams,
        default_v2_search_space,
        evaluate_v2,
        rows_to_frame,
        sample_v2_config,
        write_best,
    )
except Exception as exc:  # pragma: no cover
    raise SystemExit(
        "Could not import v2 dependencies. Put run_logic_guided_v3.py in the "
        "hormuz_strategy_lab root next to run_overnight_v2.py, and make sure "
        "the hormuz_lab package is importable. Original error: " + repr(exc)
    ) from exc


# -----------------------------
# Logic doctrine / priors
# -----------------------------

HARD_LOGIC_RULES = {
    "max_mean_abs_net_exposure": 0.05,
    "max_rebalance_every": 10,
    "max_mean_concentration_hhi": 0.22,
    "max_mean_max_abs_weight": 0.16,
    "min_nonzero_weight_days": 0.20,
}

SOFT_LOGIC_PRIORS = {
    "preferred_modes": {"country_neutral_rank", "sleeve_pair_rank", "hybrid_rank"},
    "less_preferred_modes": {"global_rank", "threshold"},
    "preferred_rebalance_modes": {"confidence", "event"},
    "reasonable_turnover_ceiling": 0.65,
    "max_total_cost": 0.08,
    "min_train_active_return": -0.03,
    "min_test_active_return_warning": -0.03,
}


# -----------------------------
# Config reconstruction / mutation
# -----------------------------


def _clean_none(v: Any) -> Any:
    if isinstance(v, float) and math.isnan(v):
        return None
    if isinstance(v, str) and v.lower() in {"none", "nan", ""}:
        return None
    return v


def row_to_config(row: dict[str, Any]) -> V2Config:
    s = {k.replace("signal__", ""): _clean_none(v) for k, v in row.items() if k.startswith("signal__") and pd.notna(v)}
    p = {k.replace("portfolio__", ""): _clean_none(v) for k, v in row.items() if k.startswith("portfolio__") and pd.notna(v)}
    b = {k.replace("backtest__", ""): _clean_none(v) for k, v in row.items() if k.startswith("backtest__") and pd.notna(v)}
    return V2Config(V2SignalParams(**s), V2PortfolioParams(**p), BacktestParams(**b), str(row.get("objective", "v2_logic_guided")))


def _bounds_from_spec(spec: Any) -> tuple[float, float] | None:
    if isinstance(spec, tuple) and len(spec) == 2:
        return float(spec[0]), float(spec[1])
    if isinstance(spec, list) and spec and all(isinstance(x, (int, float)) for x in spec if x is not None):
        vals = [float(x) for x in spec if x is not None]
        if vals:
            return min(vals), max(vals)
    return None


def mutate_config(parent: V2Config, space: dict[str, Any], rng: np.random.Generator, strength: float = 0.25) -> V2Config:
    """Small local mutation around a logic-approved parent.

    Categorical variables mostly stay fixed; numeric variables jitter within the v2
    search-space bounds. This is intentionally conservative: the point is to avoid
    repeatedly discovering nonsensical high-return edge cases.
    """
    s = dict(asdict(parent.signal))
    p = dict(asdict(parent.portfolio))
    b = parent.backtest.to_dict()
    objective = parent.objective

    for key, spec in space.items():
        bucket = None
        name = None
        if key.startswith("signal__"):
            bucket = s; name = key.replace("signal__", "")
        elif key.startswith("portfolio__"):
            bucket = p; name = key.replace("portfolio__", "")
        elif key.startswith("backtest__"):
            bucket = b; name = key.replace("backtest__", "")
        elif key == "objective":
            objective = parent.objective
            continue
        else:
            continue

        current = bucket.get(name)

        # Categorical / finite grid: usually keep, sometimes choose neighbor/random.
        if isinstance(spec, list):
            if rng.random() > strength:
                continue
            valid = spec
            if current in valid and all(isinstance(x, (int, float, type(None))) for x in valid):
                # Move to a nearby value in the finite grid.
                idx = valid.index(current)
                shift = int(rng.choice([-1, 1]))
                bucket[name] = valid[int(np.clip(idx + shift, 0, len(valid) - 1))]
            else:
                bucket[name] = valid[int(rng.integers(0, len(valid)))]
            continue

        # Continuous/integer range: jitter locally.
        bounds = _bounds_from_spec(spec)
        if bounds is not None and isinstance(current, (int, float)) and current is not None:
            lo, hi = bounds
            width = hi - lo
            proposal = float(current) + float(rng.normal(0, width * strength / 2.5))
            proposal = float(np.clip(proposal, lo, hi))
            if isinstance(spec[0], int) and isinstance(spec[1], int):
                proposal = int(round(proposal))
            bucket[name] = proposal

    if p.get("min_hold", 1) > p.get("max_hold", 10):
        p["min_hold"], p["max_hold"] = p["max_hold"], p["min_hold"]

    # Logic prior: do not let gross explode in crisis mode.
    if p.get("gross", 1.0) is not None:
        p["gross"] = float(np.clip(p["gross"], 0.35, 1.6))

    return V2Config(V2SignalParams(**s), V2PortfolioParams(**p), BacktestParams(**b), objective)


# -----------------------------
# Logic audit and memo writing
# -----------------------------


def _f(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = row.get(key, default)
    try:
        if v is None or (isinstance(v, float) and not np.isfinite(v)):
            return default
        return float(v)
    except Exception:
        return default


def logic_audit(row: dict[str, Any]) -> dict[str, Any]:
    flags: list[str] = []
    warnings: list[str] = []
    strengths: list[str] = []
    directions: list[str] = []
    penalties = 0.0
    bonuses = 0.0

    mode = str(row.get("portfolio__mode", "unknown"))
    reb_mode = str(row.get("portfolio__rebalance_mode", "unknown"))
    reb_every = _f(row, "portfolio__rebalance_every", 999)
    net = _f(row, "train_mean_abs_net_exposure")
    conc = _f(row, "train_mean_concentration_hhi")
    max_abs = _f(row, "train_mean_max_abs_weight")
    active_days = _f(row, "train_nonzero_weight_days", 1.0)
    turnover = _f(row, "train_mean_turnover")
    cost = _f(row, "train_total_cost")
    train_active = _f(row, "train_active_total_return")
    test_active = _f(row, "test_active_total_return")
    train_sharpe = _f(row, "train_sharpe")
    test_sharpe = _f(row, "test_sharpe")
    train_total = _f(row, "train_total_return")
    test_total = _f(row, "test_total_return")

    # Hard logic checks.
    if net > HARD_LOGIC_RULES["max_mean_abs_net_exposure"]:
        flags.append(f"Hard fail: mean absolute net exposure {net:.3f} exceeds {HARD_LOGIC_RULES['max_mean_abs_net_exposure']:.3f}.")
        penalties += 45
        directions.append("Reduce gross, use country/sleeve-neutral modes, and verify post-cap dollar-neutrality.")
    else:
        strengths.append(f"Net exposure is controlled: {net:.3f}.")
        bonuses += 6

    if reb_every > HARD_LOGIC_RULES["max_rebalance_every"]:
        flags.append(f"Hard fail: rebalance interval {reb_every:g} exceeds the 1-10 day crisis-regime doctrine.")
        penalties += 35
        directions.append("Constrain rebalance_every to 1-10 or use confidence/event rebalancing.")
    else:
        strengths.append(f"Rebalance cadence is crisis-scale: {reb_every:g} trading days.")
        bonuses += 4

    if conc > HARD_LOGIC_RULES["max_mean_concentration_hhi"]:
        flags.append(f"Hard fail: concentration HHI {conc:.3f} is too high.")
        penalties += 25
        directions.append("Lower max_abs_weight or increase min_active_names.")
    elif conc > 0.16:
        warnings.append(f"Concentration is elevated: HHI {conc:.3f}.")
        penalties += 8
    else:
        strengths.append(f"Concentration looks controlled: HHI {conc:.3f}.")
        bonuses += 3

    if max_abs > HARD_LOGIC_RULES["max_mean_max_abs_weight"]:
        warnings.append(f"Average max single-name weight {max_abs:.3f} is high for a crisis basket.")
        penalties += 10
        directions.append("Use smaller max_abs_weight or require more active names.")

    if active_days < HARD_LOGIC_RULES["min_nonzero_weight_days"]:
        flags.append(f"Hard fail: too many cash/no-trade days; active only {active_days:.1%} of training period.")
        penalties += 20
        directions.append("Lower min_confidence_to_trade or use broader signal normalization.")

    # Thesis priors.
    if mode in SOFT_LOGIC_PRIORS["preferred_modes"]:
        strengths.append(f"Architecture mode {mode} is thesis-compatible for separating oil-exposed from non-oil-exposed assets.")
        bonuses += 7
    else:
        warnings.append(f"Architecture mode {mode} is less thesis-specific; watch for broad equity drift.")
        penalties += 7
        directions.append("Prefer country_neutral_rank, sleeve_pair_rank, or hybrid_rank unless global_rank clearly explains its causal story.")

    if reb_mode in SOFT_LOGIC_PRIORS["preferred_rebalance_modes"]:
        strengths.append(f"Rebalance mode {reb_mode} can adapt to crisis confidence rather than using a blind schedule.")
        bonuses += 4
    elif reb_every >= 7:
        warnings.append("Fixed slow rebalance may become an equity-style holding period rather than a crisis response.")
        penalties += 5
        directions.append("Try confidence/event rebalance near the same signal weights.")

    # Performance logic checks.
    if train_active < SOFT_LOGIC_PRIORS["min_train_active_return"]:
        warnings.append(f"Training active return is weak: {train_active:.2%}.")
        penalties += 12
        directions.append("Do not reward absolute return if active return versus benchmark is negative.")
    else:
        strengths.append(f"Training active return is not obviously benchmark-drift: {train_active:.2%}.")
        bonuses += 5

    if test_active < SOFT_LOGIC_PRIORS["min_test_active_return_warning"]:
        warnings.append(f"Diagnostic test active return is weak: {test_active:.2%}; treat as fragility signal, not proof of failure.")
        penalties += 8
        directions.append("Search neighboring configs with lower concentration and more event-responsive rebalance.")

    if turnover > SOFT_LOGIC_PRIORS["reasonable_turnover_ceiling"]:
        warnings.append(f"Turnover {turnover:.3f} is high; strategy may be cost/noise-chasing.")
        penalties += 7
        directions.append("Increase min_hold or confidence thresholds, but keep max_hold <= 10.")

    if cost > SOFT_LOGIC_PRIORS["max_total_cost"]:
        warnings.append(f"Total training cost {cost:.2%} is high.")
        penalties += 8
        directions.append("Lower gross, turnover, or slippage-sensitive modes.")

    # Generalization sanity.
    if train_sharpe > 2.5 and test_sharpe < 0:
        warnings.append("Train Sharpe is excellent but diagnostic test Sharpe is negative; likely overfit or regime-specific.")
        penalties += 15
    elif train_sharpe > 0 and test_sharpe > 0:
        strengths.append("Train/test Sharpe signs agree in the right direction.")
        bonuses += 5

    if train_total > 0 and test_total > 0:
        strengths.append("Both training and diagnostic test total returns are positive.")
        bonuses += 4

    # Signal-weight doctrine. These are not hard rules; they prevent the optimizer from becoming pure price momentum.
    w_landed = _f(row, "signal__w_landed")
    w_congestion = _f(row, "signal__w_congestion")
    w_incident = _f(row, "signal__w_incident")
    w_depletion = _f(row, "signal__w_depletion")
    w_asset_mom = abs(_f(row, "signal__w_asset_momentum"))
    physical_weight = w_landed + w_congestion + w_incident + w_depletion
    if physical_weight < 0.75:
        warnings.append("Physical/Hormuz-specific signal mass is low; model may be using generic market behavior.")
        penalties += 9
        directions.append("Increase landed/congestion/incident/depletion neighborhoods before trusting this family.")
    else:
        strengths.append(f"Physical signal mass is meaningful: {physical_weight:.2f}.")
        bonuses += 4
    if w_asset_mom > physical_weight:
        warnings.append("Asset momentum dominates physical crisis signals; possible generic momentum model.")
        penalties += 9

    hard_fail = any(x.startswith("Hard fail") for x in flags)
    logic_score = float(np.clip(100 + bonuses - penalties, 0, 120))

    # Logic-guided score: hard-fail configs are allowed to be logged but cannot become parents/best unless explicitly allowed.
    quant = _f(row, "selection_score")
    logic_guided_score = quant + (logic_score - 70) / 12.0
    if hard_fail:
        logic_guided_score -= 100.0

    if not directions:
        directions.append("Locally refine signal weights and stress thresholds; keep architecture mostly unchanged.")

    if logic_score >= 85 and not hard_fail:
        thesis_alignment = "strong"
    elif logic_score >= 65 and not hard_fail:
        thesis_alignment = "medium"
    else:
        thesis_alignment = "weak"

    return {
        "hard_fail": hard_fail,
        "logic_score": logic_score,
        "logic_guided_score": float(logic_guided_score),
        "thesis_alignment": thesis_alignment,
        "flags": flags,
        "warnings": warnings,
        "strengths": strengths,
        "next_directions": sorted(set(directions)),
    }


def causal_story(row: dict[str, Any]) -> str:
    mode = row.get("portfolio__mode", "unknown")
    reb = f"{row.get('portfolio__rebalance_mode', 'unknown')} / {row.get('portfolio__rebalance_every', 'unknown')}d"
    parts = []
    weights = {
        "landed-cost": _f(row, "signal__w_landed"),
        "depletion": _f(row, "signal__w_depletion"),
        "congestion": _f(row, "signal__w_congestion"),
        "Brent-WTI": _f(row, "signal__w_brent_wti"),
        "Brent momentum": _f(row, "signal__w_brent_momentum"),
        "FX pressure": _f(row, "signal__w_fx_pressure"),
        "incident/news": _f(row, "signal__w_incident"),
        "sentiment relief": _f(row, "signal__w_sentiment_relief"),
        "asset momentum": _f(row, "signal__w_asset_momentum"),
        "oil beta overlay": _f(row, "signal__w_oil_beta_overlay"),
    }
    top = sorted(weights.items(), key=lambda kv: abs(kv[1]), reverse=True)[:4]
    top_txt = ", ".join([f"{k}={v:.2f}" for k, v in top])
    parts.append(f"This candidate is a {mode} architecture with {reb} rebalancing.")
    parts.append(f"Its dominant signal terms are {top_txt}.")
    if mode == "sleeve_pair_rank":
        parts.append("The intended causal story is within-country oil-exposed versus non-oil-exposed relative performance, reducing broad country beta.")
    elif mode == "country_neutral_rank":
        parts.append("The intended causal story is global stock selection while neutralizing country-level equity drift.")
    elif mode == "hybrid_rank":
        parts.append("The intended causal story mixes country/sleeve controls with cross-country stress ranking.")
    elif mode == "global_rank":
        parts.append("The story is broad cross-sectional stress ranking, but this is more vulnerable to accidental market or country beta.")
    else:
        parts.append("The story is threshold-based activation; it should trade only when stress dispersion is strong enough.")
    return " ".join(parts)


def write_memo(path: Path, row: dict[str, Any], audit: dict[str, Any]) -> None:
    def bullet(xs: list[str]) -> str:
        return "\n".join(f"- {x}" for x in xs) if xs else "- None"

    md = f"""# Logic Memo: Config {row.get('config_index', 'unknown')}

## Causal story
{causal_story(row)}

## Key metrics

| Metric | Train | Test | Full |
|---|---:|---:|---:|
| Total return | {_f(row, 'train_total_return'):.2%} | {_f(row, 'test_total_return'):.2%} | {_f(row, 'full_total_return'):.2%} |
| Active return | {_f(row, 'train_active_total_return'):.2%} | {_f(row, 'test_active_total_return'):.2%} | {_f(row, 'full_active_total_return'):.2%} |
| Sharpe | {_f(row, 'train_sharpe'):.2f} | {_f(row, 'test_sharpe'):.2f} | {_f(row, 'full_sharpe'):.2f} |
| Max drawdown | {_f(row, 'train_max_drawdown'):.2%} | {_f(row, 'test_max_drawdown'):.2%} | {_f(row, 'full_max_drawdown'):.2%} |
| Mean abs net exposure | {_f(row, 'train_mean_abs_net_exposure'):.3f} | {_f(row, 'test_mean_abs_net_exposure'):.3f} | {_f(row, 'full_mean_abs_net_exposure'):.3f} |
| Mean turnover | {_f(row, 'train_mean_turnover'):.3f} | {_f(row, 'test_mean_turnover'):.3f} | {_f(row, 'full_mean_turnover'):.3f} |
| Concentration HHI | {_f(row, 'train_mean_concentration_hhi'):.3f} | {_f(row, 'test_mean_concentration_hhi'):.3f} | {_f(row, 'full_mean_concentration_hhi'):.3f} |

## Logic audit

- Thesis alignment: **{audit['thesis_alignment']}**
- Logic score: **{audit['logic_score']:.1f}**
- Quant selection score: **{_f(row, 'selection_score'):.3f}**
- Logic-guided score: **{audit['logic_guided_score']:.3f}**
- Hard fail: **{audit['hard_fail']}**

### Strengths
{bullet(audit['strengths'])}

### Warnings
{bullet(audit['warnings'])}

### Flags
{bullet(audit['flags'])}

### Recommended next directions
{bullet(audit['next_directions'])}

## Full flat config

```json
{json.dumps({k: row[k] for k in row if '__' in k or k in ['objective', 'config_index']}, indent=2, default=str)}
```
"""
    path.write_text(md, encoding="utf-8")


# -----------------------------
# Main loop
# -----------------------------


def main() -> None:
    ap = argparse.ArgumentParser(description="Logic-guided Hormuz v3 search: metrics as evidence, logic as governor.")
    ap.add_argument("--input-dir", type=str, default=None)
    ap.add_argument("--out-dir", type=str, default="outputs_logic_v3")
    ap.add_argument("--n-iter", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--test-start", type=str, default=None)
    ap.add_argument("--train-end", type=str, default=None)
    ap.add_argument("--closure-date", type=str, default="2026-02-28")
    ap.add_argument("--checkpoint-every", type=int, default=1)
    ap.add_argument("--memo-every", type=int, default=1)
    ap.add_argument("--best-every", type=int, default=25)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--synthetic-days", type=int, default=160)
    ap.add_argument("--explore-rate", type=float, default=0.35, help="Probability of a fresh random candidate instead of mutating a logic-approved parent.")
    ap.add_argument("--mutation-strength", type=float, default=0.22)
    ap.add_argument("--allow-logical-breaks", action="store_true", help="Allow hard-fail configs to become parents/best. Usually do not use this.")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    memo_dir = out_dir / "logic_memos"
    memo_dir.mkdir(exist_ok=True)
    ckpt_path = out_dir / "logic_v3_checkpoint.csv"
    top_path = out_dir / "logic_v3_top50_checkpoint.csv"
    heartbeat = out_dir / "logic_v3_heartbeat.txt"

    if args.input_dir:
        bundle = load_bundle_from_csv_dir(args.input_dir)
        print(f"Loaded data from {args.input_dir}: {len(bundle.prices_local)} days, {len(bundle.assets())} assets")
    else:
        bundle = make_synthetic_hormuz_data(seed=args.seed, n_days=args.synthetic_days)
        print("No input dir supplied. Running synthetic smoke-test bundle.")

    base = V2Config(
        signal=V2SignalParams(closure_date=args.closure_date),
        portfolio=V2PortfolioParams(),
        backtest=BacktestParams(),
        objective="v2_logic_guided",
    )
    space = default_v2_search_space(quick=args.quick)
    rng = np.random.default_rng(args.seed)

    rows: list[dict[str, Any]] = []
    start_i = 0
    if args.resume and ckpt_path.exists():
        old = pd.read_csv(ckpt_path)
        rows = old.to_dict("records")
        start_i = len(rows)
        # Deterministic RNG advance: approximate by consuming same candidate count.
        for _ in range(start_i):
            _ = sample_v2_config(base, space, rng)
        print(f"Resuming from {start_i} existing configs; target total {args.n_iter}")

    def eligible_parent_frame() -> pd.DataFrame:
        df = pd.DataFrame(rows)
        if df.empty or "logic_guided_score" not in df.columns:
            return pd.DataFrame()
        if not args.allow_logical_breaks and "logic_hard_fail" in df.columns:
            df = df[~df["logic_hard_fail"].astype(bool)]
        if df.empty:
            return pd.DataFrame()
        return df.sort_values("logic_guided_score", ascending=False).head(30)

    t0 = time.time()
    best_logic_score = max([r.get("logic_guided_score", -np.inf) for r in rows], default=-np.inf)

    for i in range(start_i, args.n_iter):
        parents = eligible_parent_frame()
        if len(parents) and rng.random() > args.explore_rate:
            parent_row = parents.sample(1, random_state=int(rng.integers(0, 2**31 - 1))).iloc[0].to_dict()
            config = mutate_config(row_to_config(parent_row), space, rng, strength=args.mutation_strength)
            proposal_source = f"mutated_parent_{parent_row.get('config_index', 'unknown')}"
        else:
            config = sample_v2_config(base, space, rng)
            proposal_source = "fresh_random"

        artifacts: dict[str, Any] | None = None
        try:
            row, artifacts = evaluate_v2(bundle, config, train_end=args.train_end, test_start=args.test_start)
            row["config_index"] = i + 1
            row["proposal_source"] = proposal_source
            row["error"] = None
            audit = logic_audit(row)
            row.update({
                "logic_score": audit["logic_score"],
                "logic_guided_score": audit["logic_guided_score"],
                "logic_thesis_alignment": audit["thesis_alignment"],
                "logic_hard_fail": audit["hard_fail"],
                "logic_flags": " | ".join(audit["flags"]),
                "logic_warnings": " | ".join(audit["warnings"]),
                "logic_next_directions": " | ".join(audit["next_directions"]),
            })
        except Exception as exc:
            row = {**config.to_flat_dict(), "config_index": i + 1, "proposal_source": proposal_source, "selection_score": -np.inf, "logic_guided_score": -np.inf, "logic_score": 0.0, "logic_hard_fail": True, "error": repr(exc)}
            audit = {"logic_score": 0.0, "logic_guided_score": -np.inf, "thesis_alignment": "error", "hard_fail": True, "flags": [repr(exc)], "warnings": [], "strengths": [], "next_directions": ["Fix execution error before interpreting performance."]}

        rows.append(row)

        if (i + 1) % max(1, args.memo_every) == 0 and row.get("error") is None:
            write_memo(memo_dir / f"config_{i+1:05d}_memo.md", row, audit)

        improved = row.get("logic_guided_score", -np.inf) > best_logic_score and (args.allow_logical_breaks or not row.get("logic_hard_fail", False))
        if improved:
            best_logic_score = float(row.get("logic_guided_score", -np.inf))
            if artifacts is not None:
                write_best(out_dir, row, artifacts, prefix="best_logic_v3")
                write_memo(out_dir / "best_logic_v3_memo.md", row, audit)

        if (i + 1) % max(1, args.checkpoint_every) == 0 or i + 1 == args.n_iter:
            df = pd.DataFrame(rows)
            if "logic_guided_score" in df.columns:
                df = df.sort_values("logic_guided_score", ascending=False, na_position="last")
            df.to_csv(ckpt_path, index=False)
            df.head(50).to_csv(top_path, index=False)
            elapsed = max(1e-9, time.time() - t0)
            done_now = i + 1 - start_i
            sec_per = elapsed / max(1, done_now)
            eta = sec_per * max(0, args.n_iter - (i + 1))
            best_row = df.iloc[0].to_dict() if len(df) else {}
            hb = (
                f"completed={i+1}/{args.n_iter}\n"
                f"best_logic_guided_score={best_row.get('logic_guided_score', np.nan)}\n"
                f"best_quant_selection_score={best_row.get('selection_score', np.nan)}\n"
                f"best_config_index={best_row.get('config_index', 'unknown')}\n"
                f"best_mode={best_row.get('portfolio__mode', 'unknown')}\n"
                f"best_rebalance={best_row.get('portfolio__rebalance_mode', 'unknown')}:{best_row.get('portfolio__rebalance_every', 'unknown')}\n"
                f"best_logic_alignment={best_row.get('logic_thesis_alignment', 'unknown')}\n"
                f"avg_seconds_per_config={sec_per:.3f}\n"
                f"eta_seconds={eta:.1f}\n"
                f"last_source={proposal_source}\n"
                f"last_error={row.get('error')}\n"
            )
            heartbeat.write_text(hb, encoding="utf-8")
            print(hb.replace("\n", " | "))

    final = pd.DataFrame(rows)
    if "logic_guided_score" in final.columns:
        final = final.sort_values("logic_guided_score", ascending=False, na_position="last")
    final.to_csv(out_dir / "logic_v3_results.csv", index=False)

    # Rebuild final best from rows, in case best was from resumed checkpoint.
    if len(final):
        if args.allow_logical_breaks:
            best = final.iloc[0].to_dict()
        else:
            candidates = final[~final.get("logic_hard_fail", pd.Series(False, index=final.index)).astype(bool)]
            best = (candidates.iloc[0] if len(candidates) else final.iloc[0]).to_dict()
        try:
            best_config = row_to_config(best)
            row, artifacts = evaluate_v2(bundle, best_config, train_end=args.train_end, test_start=args.test_start)
            row["config_index"] = best.get("config_index")
            audit = logic_audit(row)
            row.update({
                "logic_score": audit["logic_score"],
                "logic_guided_score": audit["logic_guided_score"],
                "logic_thesis_alignment": audit["thesis_alignment"],
                "logic_hard_fail": audit["hard_fail"],
            })
            write_best(out_dir, row, artifacts, prefix="best_logic_v3")
            write_memo(out_dir / "best_logic_v3_memo.md", row, audit)
        except Exception as exc:
            print(f"Could not rebuild final best artifacts: {exc!r}")

    print(f"\nWrote logic-guided outputs to {out_dir.resolve()}")


if __name__ == "__main__":
    main()
