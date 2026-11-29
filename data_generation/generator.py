"""
DairyChain AI - synthetic data generator (v2: demand -> planning -> production -> cartons).

EVERYTHING PRODUCED HERE IS SIMULATED. It is not real industrial or market data.

Layers, simulated in this order:
  1. market demand (liters/day)       demand.py    trend, weekday, season, events, hidden shocks
  2. production plan (liters/day)     planning.py  planner sees only the past + public calendar
  3. actual production                plan x plant reaction x noise, limited by line capacity and milk
  4. packaging consumption (cartons)  liters / carton volume x (1 + waste)
  5. inventory and ordering           modules/simulation.py  (any ordering policy; AS-IS = HistoryPolicy)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data_generation.demand import generate_market_demand
from data_generation.planning import planner_forecast, production_plan, raw_milk_series
from modules.simulation import HistoryPolicy, simulate


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


SCENARIOS = ("normal", "scheduled_surge", "unexpected_surge", "packaging_disruption")


def generate_exogenous(cfg: dict, scenario: str = "normal", seed: int | None = None) -> dict:
    """
    The EXOGENOUS world of a scenario: everything that does not depend on stock or on the ordering
    policy (demand, milk, planner, production, cartons required, lead-time and disruption draws).
    Any ordering policy can then be simulated in exactly the same world (see modules/simulation.py).

    normal               no unusual event
    scheduled_surge      +25% demand for 45 days; the planner KNOWS the schedule (28 days ahead)
    unexpected_surge     the SAME demand surge, but the planner does NOT know it
    packaging_disruption normal demand; orders that are OPEN during the disruption window (placed
                         before its end and not due before its start, i.e. including shipments already
                         in transit) may be delayed:
                         lead_time_days = base_lead_time_days + supplier_delay_days
    """
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}; choose one of {SCENARIOS}")
    surge = scenario in ("scheduled_surge", "unexpected_surge")        # demand really increases
    planner_knows_surge = scenario == "scheduled_surge"                # ... but only this one is announced
    seed = cfg["project"]["random_seed"] if seed is None else seed
    # One independent random stream per mechanism, so changing one mechanism (e.g. a supplier
    # disruption) can never change the draws of another (demand, milk, production...).
    names = ("demand", "milk", "execution", "ordering", "supply")
    rngs = dict(zip(names, (np.random.default_rng(c) for c in np.random.SeedSequence(seed).spawn(len(names)))))

    n = cfg["simulation"]["n_days"]
    warm = cfg["planning"]["warmup_days"]
    prod, prc, hp = cfg["production"], cfg["procurement"], cfg["history_policy"]
    vol, waste = cfg["product"]["carton_volume_l"], cfg["product"]["waste_rate"]

    start = pd.Timestamp(cfg["simulation"]["start_date"])
    all_dates = pd.date_range(start - pd.Timedelta(days=warm), periods=n + warm, freq="D")
    dates = all_dates[warm:]

    # ---- Layer 1: demand (with a warm-up period so the planner has history on day 0)
    demand_all, comp = generate_market_demand(cfg, all_dates, rngs["demand"], surge=surge, day0=warm)
    # ---- Layer 2: planner (28 days ahead, past demand only), limited by capacity and milk
    # What the planner is TOLD about the surge: the real schedule, or nothing (zeros). Passing zeros
    # (not just hiding a flag) is what makes the unexpected surge truly unexpected.
    surge_known = comp["surge"].to_numpy() if planner_knows_surge else np.zeros(len(all_dates))
    forecast_all = planner_forecast(demand_all, all_dates, comp["events"].to_numpy(), surge_known, cfg)
    demand_l, forecast_l = demand_all[warm:], forecast_all[warm:]
    surge_flag = comp["surge"].to_numpy()[warm:] != 0
    raw_milk = raw_milk_series(cfg, dates, rngs["milk"])
    milk_available = raw_milk * cfg["raw_milk"]["liquid_share"]
    plan = production_plan(forecast_l, milk_available, cfg)
    # ---- Layer 3: what the line tries to run, and the cartons that requires
    # Plant reaction (simulated): uses ONLY customer orders and plan of the previous days.
    lag, thr = prod["reaction_lag_days"], prod["reaction_threshold"]
    reaction = np.ones(n)
    for t in range(lag, n):
        ratio = demand_l[t - lag:t].sum() / plan[t - lag:t].sum()
        if abs(ratio - 1) > thr:
            reaction[t] = min(max(ratio, 0.5), 1.5)
    production_limit = np.minimum(prod["capacity_cap_l"], milk_available)
    production_with_noise = plan * reaction * (1 + rngs["execution"].normal(0, prod["execution_noise_std"], n))
    attempted = np.minimum(np.maximum(production_with_noise, 0), production_limit)
    requirement = np.round(attempted / vol * (1 + waste)).astype(int)

    mdm = cfg["market_demand"]
    expected_daily = (mdm["base_daily_demand_l"] * np.mean(mdm["weekday_factors"])
                      * (1 + waste) / vol)

    # ---- Random draws used by the inventory loop, pre-drawn PER DAY: whatever happens to stock,
    # day t always sees the same random numbers, so scenarios and policies stay comparable.
    ro, sc, rs = rngs["ordering"], cfg["scenarios"], rngs["supply"]
    return {
        "scenario": scenario, "n": n, "dates": dates,
        "raw_milk": raw_milk, "milk_available": milk_available, "demand_l": demand_l,
        "forecast_l": forecast_l, "plan": plan, "attempted": attempted,
        "requirement": requirement, "surge_flag": surge_flag, "expected_daily": expected_daily,
        # ordering behaviour of the AS-IS history (late ordering) and normal lead times
        "late_u": ro.random(n),
        "late_len": ro.integers(hp["late_order_delay_days"][0], hp["late_order_delay_days"][1] + 1, n),
        "lead_draw": ro.normal(prc["lead_time_mean_days"], prc["lead_time_std_days"], n),
        # Supplier disruption randomness has its OWN stream and is drawn in EVERY scenario (and only
        # used in 'packaging_disruption'), so it can never change demand, milk, production or the
        # normal lead-time draws.
        "dis_u": rs.random(n),
        "dis_delay": rs.integers(sc["supplier_disruption_delay_days"][0],
                                 sc["supplier_disruption_delay_days"][1] + 1, n),
        "disruption_on": scenario == "packaging_disruption",
    }


def generate_dataset(cfg: dict, scenario: str = "normal", seed: int | None = None):
    """Return (daily_df, orders_df) of the AS-IS history in this scenario. All data is synthetic."""
    exo = generate_exogenous(cfg, scenario, seed)
    return simulate(exo, cfg, HistoryPolicy(cfg, exo))


def save_dataset(daily, orders, out_dir: str, tag: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / f"daily_{tag}.csv", index=False)
    orders.to_csv(out / f"orders_{tag}.csv", index=False)


def load_dataset(out_dir: str, tag: str):
    out = Path(out_dir)
    daily = pd.read_csv(out / f"daily_{tag}.csv", parse_dates=["date"])
    orders = pd.read_csv(out / f"orders_{tag}.csv",
                         parse_dates=["order_date", "arrival_date"])
    return daily, orders