"""
AS-IS vs TO-BE simulation on SIMULATED demand.

Both policies face the SAME daily carton requirement and the SAME random lead times
(same seed), so the only difference is the ordering policy.

  AS-IS : a SIMULATED REPRESENTATION of late ordering (reactive trigger + occasional delay).
          It is an assumption, NOT observed company behavior.
  TO-BE : weekly review using a demand forecast, safety stock and recommend_order().

Forecasters have the signature f(req, t, horizon) and may only use req[:t+1]
(except perfect_forecaster, which is a benchmark that sees the future).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from modules.inventory import safety_stock, z_value
from modules.procurement import recommend_order
from modules.shortage_detection import detect_shortage

HORIZON = 60


# ---------------------------------------------------------------- forecasters
def seasonal_naive_forecaster(req, t: int, horizon: int = HORIZON, weeks: int = 4) -> np.ndarray:
    """Same weekday, averaged over the last `weeks` weeks. Uses only req[:t+1]."""
    req = np.asarray(req, dtype=float)
    if t < 7 * weeks:                                   # not enough history yet
        return np.full(horizon, req[: t + 1].mean())
    out = np.empty(horizon)
    for h in range(1, horizon + 1):
        k0 = -(-h // 7)                                 # ceil(h / 7)
        out[h - 1] = np.mean([req[t + h - 7 * (k0 + j)] for j in range(weeks)])
    return out


def perfect_forecaster(req, t: int, horizon: int = HORIZON) -> np.ndarray:
    """Benchmark only: knows the true future requirement (pads with the last 28-day mean at the end)."""
    req = np.asarray(req, dtype=float)
    fut = req[t + 1: t + 1 + horizon]
    if len(fut) < horizon:
        fut = np.concatenate([fut, np.full(horizon - len(fut), req[max(0, t - 27): t + 1].mean())])
    return fut


# ---------------------------------------------------------------- one run
def _lead_times(cfg: dict, n: int, seed: int) -> np.ndarray:
    pr = cfg["procurement"]
    rng = np.random.default_rng(seed)
    lead = np.rint(rng.normal(pr["lead_time_mean_days"], pr["lead_time_std_days"], n))
    return np.maximum(pr["min_lead_time_days"], lead).astype(int)


def simulate(req, cfg: dict, policy: str, seed: int = 0, forecaster=seasonal_naive_forecaster,
             asis_trigger_days: float | None = None):
    """Run one policy ('as_is' or 'to_be'). Returns (daily DataFrame, metrics dict)."""
    req = np.asarray(req, dtype=int)
    n = len(req)
    pr, pol, hp = cfg["procurement"], cfg["policy"], cfg["history_policy"]
    R, moq = pol["review_period_days"], pr["moq_cartons"]
    L_mean, L_std = pr["lead_time_mean_days"], pr["lead_time_std_days"]
    win_days = hp["demand_estimate_window_days"]
    trigger = pol["asis_order_trigger_days_of_cover"] if asis_trigger_days is None else asis_trigger_days
    z = z_value(pol["service_level"])

    lead = _lead_times(cfg, n, seed)                    # same for both policies
    rng2 = np.random.default_rng(seed + 10_000)         # randomness of the AS-IS delay
    late_flag = rng2.random(n) < hp["late_order_probability"]
    lo, hi = hp["late_order_delay_days"]
    late_delay = rng2.integers(lo, hi + 1, n)

    stock = int(pr["initial_stock_cartons"])
    pipeline: dict[int, int] = {}                       # arrival day -> cartons
    hold_until = None
    rows, n_orders, n_urgent = [], 0, 0

    for t in range(n):
        arrived = pipeline.pop(t, 0)
        stock += arrived
        need = int(req[t])
        used = min(need, stock)
        stock -= used
        unmet = need - used

        placed = 0
        if t % R == 0:
            avg = float(req[max(0, t + 1 - win_days): t + 1].mean())
            incoming = {d - t: q for d, q in pipeline.items()}     # days ahead
            position = stock + sum(incoming.values())
            qty = 0
            if policy == "as_is":
                if position < trigger * avg:
                    if hold_until is None and late_flag[t]:
                        hold_until = t + int(late_delay[t])         # simulated late ordering
                    elif hold_until is not None and t < hold_until:
                        pass
                    else:
                        qty = int(math.ceil((hp["order_up_to_days_cover"] * avg - position) / moq) * moq)
                        hold_until = None
                else:
                    hold_until = None
            else:
                fc = forecaster(req, t, HORIZON)
                sd = float(req[max(0, t - 89): t + 1].std())
                ss = safety_stock(z, L_mean, avg, sd, L_std)
                qty = recommend_order(stock, fc, incoming, L_mean, R, ss, moq)["quantity"]

            if qty > 0:
                # same yardstick for both policies: was this order already (nearly) too late?
                monitor = seasonal_naive_forecaster(req, t)
                risk = detect_shortage(stock, monitor, incoming, L_mean, 0.0, R)["risk_level"]
                n_urgent += risk in ("critical", "high")
                pipeline[t + int(lead[t])] = pipeline.get(t + int(lead[t]), 0) + qty
                n_orders += 1
                placed = qty

        rows.append((t, need, used, unmet, arrived, placed, stock))

    daily = pd.DataFrame(rows, columns=["day", "requirement", "consumption", "unmet",
                                        "arrivals", "order_placed", "stock_end_of_day"])
    metrics = {
        "stockout_days": int((daily["unmet"] > 0).sum()),
        "unmet_cartons": int(daily["unmet"].sum()),
        "service_level_pct": round(float(100 * (1 - daily["unmet"].sum() / daily["requirement"].sum())), 2),
        "min_stock": int(daily["stock_end_of_day"].min()),
        "avg_stock": int(daily["stock_end_of_day"].mean()),
        "orders": n_orders,
        "urgent_orders": int(n_urgent),
    }
    return daily, metrics


# ---------------------------------------------------------------- comparison table
def compare_policies(scenarios: dict, cfg: dict, seeds=range(20), forecaster=seasonal_naive_forecaster,
                     forecaster_name: str = "seasonal naive", asis_triggers=(30, 45, 60)) -> pd.DataFrame:
    """
    scenarios: {"normal": req_array, "surge": req_array}.
    Every policy is run for each seed (different random lead times / delays) and averaged.
    AS-IS is run for several trigger levels, because its assumed trigger is NOT a known fact.
    """
    runs = [(f"AS-IS (order at {d} days of cover)", "as_is", d, forecaster) for d in asis_triggers]
    runs.append((f"TO-BE ({forecaster_name})", "to_be", None, forecaster))
    out = []
    for scen, req in scenarios.items():
        for label, policy, d, fc in runs:
            res = [simulate(req, cfg, policy, seed=s, forecaster=fc, asis_trigger_days=d)[1] for s in seeds]
            df = pd.DataFrame(res)
            row = {"scenario": scen, "policy": label, **df.mean().round(1).to_dict(),
                   "stockout_days_std": round(df["stockout_days"].std(), 1), "n_seeds": len(df),
                   "data_source": "synthetic"}
            out.append(row)
    return pd.DataFrame(out)


# ---------------------------------------------------------------- step 6: value of the forecast
def moving_average_forecaster(req, t: int, horizon: int = HORIZON, window: int = 28) -> np.ndarray:
    """Weak baseline: one flat number (mean of the last `window` days). Uses only req[:t+1]."""
    req = np.asarray(req, dtype=float)
    return np.full(horizon, req[max(0, t + 1 - window): t + 1].mean())


def compare_forecasters(scenarios: dict, cfg: dict, forecasters: dict, seeds=range(20)) -> pd.DataFrame:
    """
    TO-BE run with different forecasters (same demand, same lead times).
    forecasters: {"name": function(req, t, horizon)}.  Shows how much the benefit
    depends on forecast quality and how much on ordering earlier with safety stock.
    """
    out = []
    for scen, req in scenarios.items():
        for name, fc in forecasters.items():
            df = pd.DataFrame([simulate(req, cfg, "to_be", seed=s, forecaster=fc)[1] for s in seeds])
            out.append({"scenario": scen, "forecaster": name, **df.mean().round(1).to_dict(),
                        "stockout_days_std": round(df["stockout_days"].std(), 1),
                        "n_seeds": len(df), "data_source": "synthetic"})
    return pd.DataFrame(out)