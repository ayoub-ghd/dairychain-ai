"""
Inventory formulas (transparent, no machine learning). ALL NUMBERS IN THE PoC ARE SIMULATED.

Notation (all quantities in cartons, times in days)
  L   lead time (mean)          R   review period          P = L + R   protection interval
  D_P expected demand over P    sigma_D_P  uncertainty of that forecast total
  z   service-level factor      sigma_L    standard deviation of the lead time

  safety stock   SS = z * sqrt( sigma_D_P^2 + (dbar * sigma_L)^2 ),   dbar = D_P / P
  reorder point  s  = D_P + SS
The first term covers forecast error, the second covers lead-time variability.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np


def service_level_to_z(service_level: float) -> float:
    """z such that P(Z <= z) = service_level (95% -> 1.645)."""
    return NormalDist().inv_cdf(service_level)


def round_up_to_moq(qty: float, moq: int) -> int:
    """Smallest multiple of the minimum order quantity that is >= qty."""
    return int(math.ceil(qty / moq) * moq)


def safety_stock(z: float, sigma_demand_total: float, mean_daily_demand: float,
                 lead_time_std: float) -> float:
    return z * math.sqrt(sigma_demand_total ** 2 + (mean_daily_demand * lead_time_std) ** 2)


def reorder_point(expected_demand_protection: float, ss: float) -> float:
    return expected_demand_protection + ss


def days_of_coverage(stock: float, forecast) -> float:
    """Days the stock lasts if demand follows `forecast` (>= len(forecast) means 'beyond the horizon')."""
    f = np.asarray(forecast, dtype=float)
    cum = np.cumsum(f)
    over = np.nonzero(cum > stock)[0]
    if len(over) == 0:
        return float(len(f))
    k = int(over[0])
    before = cum[k - 1] if k > 0 else 0.0
    return k + (stock - before) / f[k]