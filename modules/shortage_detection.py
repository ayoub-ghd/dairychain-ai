"""
Shortage (stock-out) detection from a forward projection of stock. Transparent rules, no ML.

  projected(k) = stock + arrivals up to day k - forecast demand up to day k          k = 1..H

  CRITICAL  stock-out BEFORE a new standard order could arrive (day < L): ordering now is too late
            -> escalate to a human, look at the existing shipments / alternative suppliers
  HIGH      stock-out between day L and L+R: an order is needed now (waiting one more review is too late)
  MEDIUM    no stock-out, but projected stock drops below the safety stock within L+R
  LOW       otherwise
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LEVELS = ("LOW", "MEDIUM", "HIGH", "CRITICAL")


@dataclass
class Risk:
    level: str
    first_stockout_day: int | None      # days from today (1 = tomorrow), None = none within the horizon
    min_projected_stock: float
    min_day: int


def project_stock(stock: float, forecast, arrivals: dict[int, float]) -> np.ndarray:
    """projected[k-1] = expected stock at the end of day k. `arrivals` maps day offset (1..H) -> cartons."""
    f = np.asarray(forecast, dtype=float)
    path = np.empty(len(f))
    level = float(stock)
    for k in range(1, len(f) + 1):
        level += arrivals.get(k, 0.0) - f[k - 1]
        path[k - 1] = level
    return path


def classify_risk(path, lead: int, review: int, safety_stock: float) -> Risk:
    path = np.asarray(path, dtype=float)
    horizon = min(len(path), lead + review)
    window = path[:horizon]
    neg = np.nonzero(window < 0)[0]
    first = int(neg[0]) + 1 if len(neg) else None
    k_min = int(np.argmin(window))
    if first is not None and first < lead:
        level = "CRITICAL"
    elif first is not None:
        level = "HIGH"
    elif window.min() < safety_stock:
        level = "MEDIUM"
    else:
        level = "LOW"
    return Risk(level, first, float(window.min()), k_min + 1)