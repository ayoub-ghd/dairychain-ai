"""Random Forest demand forecaster (direct multi-horizon, ratio target)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from forecasting.features import FEATURES, build_rows, first_valid_origin


class DemandForecaster:
    """
    Trains on rows (origin, horizon) built only from data known at `known_until`.
    Predicts ratio = demand / anchor, then multiplies back by the anchor.
    `cal` (public calendar features) is optional: without it the model sees only weekday and season.
    """

    def __init__(self, cfg: dict, n_estimators: int | None = None):
        f = cfg["forecasting"]
        self.cfg = cfg
        self.horizon = f["horizon_days"]
        self.ma_window = f["moving_average_window_days"]
        self.weeks = f["seasonal_naive_weeks"]
        self.plan_horizon = cfg["production"]["plan_horizon_days"]
        self.stride = f.get("train_origin_stride", 1)
        self.model = RandomForestRegressor(
            n_estimators=n_estimators or f["rf_n_estimators"],
            min_samples_leaf=f["rf_min_samples_leaf"],
            random_state=f["rf_random_state"],
            n_jobs=-1,
        )
        self.known_until: int | None = None
        self.cal: pd.DataFrame | None = None
        self.features = list(FEATURES)

    def fit(self, req, plan_c, dates: pd.DatetimeIndex, known_until: int,
            cal: pd.DataFrame | None = None) -> "DemandForecaster":
        """Train using only information available up to day `known_until` (inclusive)."""
        self.cal = cal
        self.features = list(FEATURES) + (list(cal.columns) if cal is not None else [])
        req_k = np.asarray(req, dtype=float)[: known_until + 1]
        plan_k = np.asarray(plan_c, dtype=float)[: known_until + 1]
        dates_k = dates[: known_until + 1]
        cal_k = cal.iloc[: known_until + 1] if cal is not None else None
        first = first_valid_origin(self.ma_window, self.weeks)
        origins = np.arange(first, known_until, self.stride)
        rows = build_rows(req_k, plan_k, dates_k, origins, range(1, self.horizon + 1),
                          self.plan_horizon, self.ma_window, self.weeks,
                          with_target=True, cal=cal_k)
        y = rows["actual"] / rows["anchor"]
        self.model.fit(rows[self.features], y)
        self.known_until = known_until
        return self

    def predict_rows(self, rows: pd.DataFrame) -> np.ndarray:
        """Cartons per row = predicted ratio * anchor."""
        return self.model.predict(rows[self.features]) * rows["anchor"].to_numpy()

    def forecast(self, req_to_origin, plan_c, dates: pd.DatetimeIndex, origin: int) -> np.ndarray:
        """Forecast for days origin+1 ... origin+H (shorter if the plan array ends earlier)."""
        rows = build_rows(req_to_origin, plan_c, dates, [origin], range(1, self.horizon + 1),
                          self.plan_horizon, self.ma_window, self.weeks,
                          with_target=False, cal=self.cal)
        return self.predict_rows(rows.sort_values("h"))