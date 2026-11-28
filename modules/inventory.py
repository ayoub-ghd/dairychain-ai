"""
Inventory formulas (transparent, no ML).

All inputs are in the same unit (cartons) and the same time unit (days).
SIMULATED assumptions only: nothing here is real company data.
"""
from __future__ import annotations

import math
from statistics import NormalDist


def days_of_coverage(stock: float, avg_daily_demand: float) -> float:
    """How many days the current stock lasts at the average daily demand."""
    if avg_daily_demand <= 0:
        return math.inf
    return stock / avg_daily_demand


def z_value(service_level: float) -> float:
    """z for a service level, e.g. 0.95 -> about 1.645."""
    if not 0.5 <= service_level < 1:
        raise ValueError("service_level must be in [0.5, 1)")
    return NormalDist().inv_cdf(service_level)


def safety_stock(z: float, lead_time_mean: float, demand_mean: float,
                 demand_std: float, lead_time_std: float = 0.0) -> float:
    """
    z * sqrt(L * sigma_d^2 + d^2 * sigma_L^2)
      L = mean lead time, d = mean daily demand,
      sigma_d = std of daily demand, sigma_L = std of lead time.
    """
    variance = lead_time_mean * demand_std ** 2 + demand_mean ** 2 * lead_time_std ** 2
    return z * math.sqrt(variance)


def reorder_point(demand_mean: float, lead_time_mean: float, safety_stock_qty: float) -> float:
    """Demand during the lead time plus the safety stock."""
    return demand_mean * lead_time_mean + safety_stock_qty