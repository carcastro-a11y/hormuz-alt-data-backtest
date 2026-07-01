from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from .data import DataBundle, compute_usd_returns
from .features import feature_panel_to_long_frame, _stack_wide

try:  # optional but expected in a normal data-science environment
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import ElasticNet, Ridge
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
except Exception:  # pragma: no cover - fallback for minimal environments
    GradientBoostingRegressor = None
    RandomForestRegressor = None
    ElasticNet = None
    Ridge = None
    Pipeline = None
    StandardScaler = None


@dataclass(frozen=True)
class MLParams:
    model_name: str = "ridge"  # ridge, elasticnet, gbrt, rf
    horizon_days: int = 5
    min_train_days: int = 30
    retrain_every: int = 5
    alpha: float = 1.0
    l1_ratio: float = 0.15
    n_estimators: int = 150
    max_depth: int = 2
    random_state: int = 42


def _make_model(params: MLParams):
    if Pipeline is None:
        raise ImportError("scikit-learn is required for ML architectures. Install scikit-learn or use signal_mode='handcrafted'.")
    name = params.model_name.lower()
    if name == "ridge":
        return Pipeline([("scale", StandardScaler()), ("model", Ridge(alpha=params.alpha))])
    if name == "elasticnet":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                ("model", ElasticNet(alpha=params.alpha, l1_ratio=params.l1_ratio, max_iter=10_000)),
            ]
        )
    if name == "gbrt":
        return GradientBoostingRegressor(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
            random_state=params.random_state,
        )
    if name == "rf":
        return RandomForestRegressor(
            n_estimators=params.n_estimators,
            max_depth=params.max_depth,
            min_samples_leaf=5,
            random_state=params.random_state,
            n_jobs=-1,
        )
    raise ValueError(f"Unknown ML model: {params.model_name}")


def make_forward_return_target(asset_returns: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """Next-horizon cumulative return, known only after the horizon completes."""
    return asset_returns.shift(-1).rolling(horizon_days).apply(lambda x: np.prod(1 + x) - 1, raw=True).shift(-(horizon_days - 1))


def predict_panel_returns(
    bundle: DataBundle,
    panels: dict[str, pd.DataFrame],
    params: MLParams,
) -> pd.DataFrame:
    """Expanding-window panel forecast of next-horizon USD returns.

    The function stacks country/date observations, trains only on target returns
    whose full horizon is already known, and emits a date x asset forecast panel.
    """
    b = bundle.aligned()
    assets = b.assets()
    X_long = feature_panel_to_long_frame(panels)
    asset_ret = compute_usd_returns(b.prices_local, b.fx_usd_per_local)
    y_panel = make_forward_return_target(asset_ret, params.horizon_days)
    y_long = _stack_wide(y_panel).rename("target")
    y_long.index = y_long.index.set_names(["date", "ticker"])

    all_dates = b.prices_local.index
    forecasts = pd.DataFrame(np.nan, index=all_dates, columns=assets)
    model = None
    last_train_date = None

    for i, pred_date in enumerate(all_dates):
        if i < params.min_train_days:
            continue
        # Targets through this date would require future returns. Cut off by horizon.
        train_cutoff = all_dates[max(0, i - params.horizon_days)]
        should_retrain = (
            model is None
            or last_train_date is None
            or (i % max(params.retrain_every, 1) == 0)
        )
        if should_retrain:
            train_idx = X_long.index.get_level_values("date") <= train_cutoff
            y_train = y_long.loc[train_idx]
            X_train = X_long.loc[train_idx]
            valid = y_train.notna()
            if valid.sum() < max(20, len(assets) * 3):
                continue
            model = _make_model(params)
            model.fit(X_train.loc[valid].values, y_train.loc[valid].values)
            last_train_date = train_cutoff

        pred_index = pd.MultiIndex.from_product([[pred_date], assets], names=["date", "ticker"])
        X_pred = X_long.reindex(pred_index).fillna(0.0)
        forecasts.loc[pred_date, assets] = model.predict(X_pred.values)

    # Convert expected returns into stress signal: high forecast = long, low = short.
    # Portfolio expects high signal to be short, so multiply by -1.
    return -forecasts.fillna(0.0)
