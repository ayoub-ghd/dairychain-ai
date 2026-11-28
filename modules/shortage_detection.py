"""
Shortage detection: project stock forward and decide whether a stockout can still be prevented.

SIMULATED assumptions only. Rule-based and transparent (no ML here): the ML only
supplies the forecast.

Convention (same as the data generator): deliveries arriving on day t are added
BEFORE that day's consumption.

    projected_stock(t) = projected_stock(t-1) + arrivals(t) - forecast(t),  t = 1..H
"""
from __future__ import annotations

import numpy as np


def project_stock(stock: float, forecast, incoming: dict[int, float] | None = None) -> np.ndarray:
    """Projected end-of-day stock for days 1..H. Not clipped at zero: a negative value is a shortfall."""
    forecast = np.asarray(forecast, dtype=float)
    incoming = incoming or {}
    out = np.empty(len(forecast))
    level = float(stock)
    for i, demand in enumerate(forecast):
        day = i + 1
        level += incoming.get(day, 0.0) - demand
        out[i] = level
    return out


def detect_shortage(stock: float, forecast, incoming: dict[int, float] | None,
                    lead_time_days: float, safety_stock_qty: float = 0.0,
                    review_period_days: int = 7) -> dict:
    """
    Risk levels:
      critical : stockout day <= lead time -> an order placed today cannot arrive in time
      high     : an order must be placed now (the deadline is within one review period)
      medium   : stockout later in the horizon, or stock falls below safety stock
      low      : no stockout and no safety-stock breach in the horizon
    """
    projected = project_stock(stock, forecast, incoming)
    days = np.arange(1, len(projected) + 1)

    below_zero = days[projected < 0]
    below_safety = days[projected < safety_stock_qty]
    stockout_day = int(below_zero[0]) if len(below_zero) else None
    safety_day = int(below_safety[0]) if len(below_safety) else None
    min_stock = float(projected.min())

    deadline = None if stockout_day is None else stockout_day - lead_time_days
    if stockout_day is not None and deadline <= 0:
        risk = "critical"
    elif stockout_day is not None and deadline <= review_period_days:
        risk = "high"
    elif stockout_day is not None or safety_day is not None:
        risk = "medium"
    else:
        risk = "low"

    return {
        "risk_level": risk,
        "stockout_day": stockout_day,                 # days from today, None if none in the horizon
        "order_deadline_days": deadline,              # days left to place an order that arrives in time
        "below_safety_day": safety_day,
        "min_projected_stock": min_stock,
        "shortfall_cartons": max(0.0, -min_stock),
        "horizon_covers_lead_time": len(projected) >= lead_time_days,
        "projected_stock": projected,
    }