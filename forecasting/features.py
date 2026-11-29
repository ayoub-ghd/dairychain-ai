"""
Leak-free feature construction for DIRECT multi-horizon demand forecasting.

A forecast is made at an ORIGIN day t (end of day t) for target days t+1 ... t+H.
Everything used for the features is known at the origin:
  * demand history up to and including day t,
  * the production plan for the next `plan_horizon` days (assumed known in advance),
  * the PUBLIC calendar (dates of events - never their effect sizes).

Key design choice (extrapolation safety): the Random Forest does NOT predict cartons
directly. It predicts a RATIO  y = demand / anchor  where
  anchor = planned cartons   if the plan is known for that day (h <= plan_horizon)
  anchor = recent level      otherwise (mean demand of the last 28 days).
Ratios stay in a stable range even when demand levels rise (trend, surge), so the forest
is not asked to predict outside its training range.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_generation.calendar_events import calendar_features

FEATURES = ["h", "plan_known", "dow", "doy_sin", "doy_cos", "snaive_ratio"]
BASELINE_COLUMNS = {
    "moving_average": "pred_moving_average",
    "seasonal_naive": "pred_seasonal_naive",
    "plan_naive": "pred_plan_naive",
}


def planned_cartons(plan_l, cfg: dict) -> np.ndarray:
    """Cartons needed if the plan is executed exactly (liters / carton volume * (1 + waste))."""
    vol = cfg["product"]["carton_volume_l"]
    waste = cfg["product"]["waste_rate"]
    return np.asarray(plan_l, dtype=float) / vol * (1 + waste)


def make_calendar(dates: pd.DatetimeIndex, cfg: dict) -> pd.DataFrame:
    """Public calendar features (event DATES only) for every day."""
    return calendar_features(dates, cfg["market_demand"]["events"])


def rolling_level(req, window: int) -> np.ndarray:
    """level[t] = mean(req[t-window+1 .. t]); NaN for the first window-1 days."""
    req = np.asarray(req, dtype=float)
    cs = np.concatenate([[0.0], np.cumsum(req)])
    level = np.full(len(req), np.nan)
    t = np.arange(window - 1, len(req))
    level[t] = (cs[t + 1] - cs[t + 1 - window]) / window
    return level


def first_valid_origin(ma_window: int, snaive_weeks: int) -> int:
    """Earliest origin with enough history for every feature."""
    return max(ma_window - 1, 7 * snaive_weeks - 1)


def build_rows(req, plan_c, dates: pd.DatetimeIndex, origins, horizons,
               plan_horizon: int, ma_window: int = 28, snaive_weeks: int = 4,
               with_target: bool = True, cal: pd.DataFrame | None = None) -> pd.DataFrame:
    """
    One row per (origin, horizon). `req` is only read at indices <= origin (features) and,
    if with_target, at the target day (for training / evaluation).
    `plan_c`, `dates` (and `cal`) must cover every target day.
    """
    plan_c = np.asarray(plan_c, dtype=float)
    n = len(plan_c)
    req = np.asarray(req, dtype=float)
    if with_target and len(req) != n:
        raise ValueError("with_target=True needs req and plan_c of equal length")
    origins = np.asarray(origins, dtype=int)
    if len(origins) and origins.min() < first_valid_origin(ma_window, snaive_weeks):
        raise ValueError("origin too early: not enough history for the features")
    if len(origins) and origins.max() >= len(req):
        raise ValueError("origin beyond available demand history")

    level = rolling_level(req, ma_window)
    dow = np.asarray(dates.day_of_week)
    doy = np.asarray(dates.day_of_year)
    cal_arr = cal.to_numpy() if cal is not None else None
    cal_cols = list(cal.columns) if cal is not None else []

    frames = []
    for h in horizons:
        T = origins + h
        keep = T < n
        o, Th = origins[keep], T[keep]
        if len(o) == 0:
            continue
        k0 = (h + 6) // 7                       # smallest k with T - 7k <= origin
        sn = np.mean([req[Th - 7 * (k0 + j)] for j in range(snaive_weeks)], axis=0)
        lv = level[o]
        known = h <= plan_horizon
        anchor = plan_c[Th] if known else lv
        ang = 2 * np.pi * doy[Th] / 365.25
        data = {
            "origin": o, "h": h, "target": Th, "plan_known": int(known),
            "dow": dow[Th], "doy_sin": np.sin(ang), "doy_cos": np.cos(ang),
            "snaive_ratio": sn / lv,
        }
        for j, c in enumerate(cal_cols):
            data[c] = cal_arr[Th, j]
        data.update({
            "level": lv, "snaive": sn, "anchor": anchor,
            "pred_moving_average": lv,
            "pred_seasonal_naive": sn,
            "pred_plan_naive": plan_c[Th] if known else sn,
            "actual": req[Th] if with_target else np.nan,
        })
        frames.append(pd.DataFrame(data))
    if not frames:
        return pd.DataFrame(columns=["origin", "h", "target", *FEATURES[1:], *cal_cols, "level",
                                     "snaive", "anchor", *BASELINE_COLUMNS.values(), "actual"])
    return pd.concat(frames, ignore_index=True)