"""
Walk-forward (expanding window) evaluation and metrics.

Time-ordered, never random: at each fold start s the model is (re)trained with data known
up to day s only, then evaluated on origins s ... s+step-1 whose targets lie in the future.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from forecasting.features import BASELINE_COLUMNS, build_rows, make_calendar
from forecasting.model import DemandForecaster

MODEL_COLUMNS = {**BASELINE_COLUMNS, "random_forest": "pred_random_forest",
                 "random_forest_no_calendar": "pred_random_forest_no_calendar"}


def model_columns(preds: pd.DataFrame) -> dict:
    """Only the models that are actually present in the predictions table."""
    return {k: v for k, v in MODEL_COLUMNS.items() if v in preds.columns}


def mae(y, yhat) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(yhat))))


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def wape(y, yhat) -> float:
    """Weighted absolute percentage error = sum|e| / sum(actual). Suitable: demand is never near 0."""
    y = np.asarray(y, dtype=float)
    return float(np.sum(np.abs(y - np.asarray(yhat))) / np.sum(y))


def walk_forward(cfg: dict, req, plan_c, dates: pd.DatetimeIndex, eval_start: int,
                 eval_end: int, n_estimators: int | None = None,
                 ablation: bool = True) -> pd.DataFrame:
    """
    Out-of-sample forecasts of all models for every origin in [eval_start, eval_end).
    The Random Forest is retrained at every fold. With ablation=True a second forest without the
    public calendar features is trained too, to measure what the calendar adds.
    """
    f = cfg["forecasting"]
    H, step = f["horizon_days"], f["retrain_every_days"]
    if eval_end + H > len(plan_c):
        raise ValueError("eval_end + horizon exceeds the available data")
    cal = make_calendar(dates, cfg)
    frames = []
    for k, s in enumerate(range(eval_start, eval_end, step)):
        origins = np.arange(s, min(s + step, eval_end))
        rows = build_rows(req, plan_c, dates, origins, range(1, H + 1),
                          cfg["production"]["plan_horizon_days"],
                          f["moving_average_window_days"], f["seasonal_naive_weeks"], cal=cal)
        full = DemandForecaster(cfg, n_estimators).fit(req, plan_c, dates, known_until=s, cal=cal)
        rows["pred_random_forest"] = full.predict_rows(rows)
        if ablation:
            nocal = DemandForecaster(cfg, n_estimators).fit(req, plan_c, dates, known_until=s)
            rows["pred_random_forest_no_calendar"] = nocal.predict_rows(rows)
        rows["fold"] = k
        frames.append(rows)
    return pd.concat(frames, ignore_index=True)


def summarize(preds: pd.DataFrame) -> pd.DataFrame:
    """Daily-level metrics over all (origin, horizon) pairs."""
    out = []
    for name, col in model_columns(preds).items():
        out.append({"model": name,
                    "MAE": mae(preds["actual"], preds[col]),
                    "RMSE": rmse(preds["actual"], preds[col]),
                    "WAPE_%": 100 * wape(preds["actual"], preds[col]),
                    "bias_%": 100 * float((preds[col] - preds["actual"]).sum() / preds["actual"].sum())})
    return pd.DataFrame(out)


def summarize_by_horizon(preds: pd.DataFrame, plan_horizon: int,
                         horizon: int) -> pd.DataFrame:
    """WAPE (%) per horizon bucket: inside the known plan, and beyond it."""
    buckets = [(1, 7), (8, plan_horizon), (plan_horizon + 1, horizon)]
    out = []
    for lo, hi in buckets:
        sub = preds[(preds["h"] >= lo) & (preds["h"] <= hi)]
        row = {"horizon_days": f"{lo}-{hi}"}
        for name, col in model_columns(preds).items():
            row[name] = 100 * wape(sub["actual"], sub[col])
        out.append(row)
    return pd.DataFrame(out)


def cumulative_metrics(preds: pd.DataFrame, window: int) -> pd.DataFrame:
    """
    Error of the TOTAL demand over the next `window` days (= lead time + review period).
    This is the quantity the ordering decision actually needs.
    """
    sub = preds[preds["h"] <= window]
    g = sub.groupby("origin")
    full = g.size() == window
    sums = g[["actual", *model_columns(preds).values()]].sum()[full]
    out = []
    for name, col in model_columns(preds).items():
        rel = (sums[col] - sums["actual"]) / sums["actual"]
        out.append({"model": name,
                    "cum_WAPE_%": 100 * float(np.abs(sums[col] - sums["actual"]).sum() / sums["actual"].sum()),
                    "cum_bias_%": 100 * float(rel.mean()),
                    "cum_rel_std_%": 100 * float(rel.std(ddof=1))})
    return pd.DataFrame(out)


def surge_stress(preds: pd.DataFrame, start: int, length: int) -> pd.DataFrame:
    """Accuracy restricted to target days inside the demand-surge window."""
    sub = preds[(preds["target"] >= start) & (preds["target"] < start + length)]
    out = []
    for name, col in model_columns(preds).items():
        out.append({"model": name,
                    "WAPE_%": 100 * wape(sub["actual"], sub[col]),
                    "bias_%": 100 * float((sub[col] - sub["actual"]).sum() / sub["actual"].sum())})
    return pd.DataFrame(out)