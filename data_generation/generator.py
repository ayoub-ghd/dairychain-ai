"""
DairyChain AI - synthetic data generator (v2: demand -> planning -> production -> cartons).

EVERYTHING PRODUCED HERE IS SIMULATED. It is not real industrial or market data.

Layers, simulated in this order:
  1. market demand (liters/day)       demand.py    trend, weekday, season, events, hidden shocks
  2. production plan (liters/day)     planning.py  planner sees only the past + public calendar
  3. actual production                plan x plant reaction x noise, limited by line capacity and milk
  4. packaging consumption (cartons)  liters / carton volume x (1 + waste)
  5. inventory and ordering           stock(t) = stock(t-1) + arrivals - consumption; weekly review
  6. supplier disruption (optional)   extra delay on shipments in transit or ordered during a window
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from data_generation.demand import generate_market_demand
from data_generation.planning import planner_forecast, production_plan, raw_milk_series


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


SCENARIOS = ("normal", "scheduled_surge", "unexpected_surge", "packaging_disruption")

ORDER_COLUMNS = [
    "order_id", "order_date", "order_quantity",
    "base_lead_time_days",      # sampled lead time WITHOUT any supplier disruption
    "supplier_delay_days",      # ADDITIONAL delay caused by the disruption (0 if none)
    "lead_time_days",           # effective lead time = base + supplier delay
    "original_arrival_date",    # scheduled arrival BEFORE any disruption
    "arrival_date",             # revised arrival (== original when not delayed); inventory uses this
    "arrived_in_history",
    "order_delay_days",         # SIMULATED late ordering by the buyer (NOT a supplier delay)
    "disruption_exposure",      # eligibility class: none | in_transit | new_order
    "data_source",
]


def generate_dataset(cfg: dict, scenario: str = "normal", seed: int | None = None):
    """
    Return (daily_df, orders_df). All data is synthetic.

    normal               no unusual event
    scheduled_surge      +25% demand for 45 days; the planner KNOWS the schedule (28 days ahead)
    unexpected_surge     the SAME demand surge, but the planner does NOT know it
    packaging_disruption normal demand; supplier shipments delayed. Eligible shipments are those
                         (a) already in transit when the window opens (original arrival day >= start)
                         and (b) orders placed inside the window. Each eligible shipment gets ONE
                         independent exposure draw (probability p) and, if hit, one extra delay.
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
    prod, prc = cfg["production"], cfg["procurement"]
    hp, pol = cfg["history_policy"], cfg["policy"]
    vol, waste = cfg["product"]["carton_volume_l"], cfg["product"]["waste_rate"]
    moq = prc["moq_cartons"]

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

    # ---- Layers 4-5: carton stock, consumption, weekly ordering
    stock = int(prc["initial_stock_cartons"])
    on_order = 0
    arrivals_by_day: dict[int, int] = {}
    consumed_history: list[int] = []
    hold_until, hold_start = None, 0
    # Ordering randomness is pre-drawn PER DAY: whatever happens to stock, day t always sees the
    # same random numbers, so scenarios stay comparable.
    ro = rngs["ordering"]
    late_u = ro.random(n)
    late_len = ro.integers(hp["late_order_delay_days"][0], hp["late_order_delay_days"][1] + 1, n)
    lead_draw = ro.normal(prc["lead_time_mean_days"], prc["lead_time_std_days"], n)

    # Supplier disruption (SIMULATED assumptions, see config.yaml). Draws come from the independent
    # "supply" stream and are pre-drawn PER ORDER DAY: an order placed on day t always uses element
    # t, so each shipment gets exactly ONE exposure decision and ONE delay length, whether it is
    # hit while in transit (day d_start) or at placement (inside the window). The streams are
    # drawn in every scenario so the supply stream is identical across scenarios.
    sc = cfg["scenarios"]
    disruption_on = scenario == "packaging_disruption"
    d_start = int(sc["supplier_disruption_start_day"])
    d_end = d_start + int(sc["supplier_disruption_duration_days"])      # window = [d_start, d_end)
    d_prob = float(sc["supplier_disruption_probability"])
    d_lo, d_hi = sc["supplier_disruption_delay_days"]
    rs = rngs["supply"]
    supply_u = rs.random(n)
    supply_len = rs.integers(d_lo, d_hi + 1, n)
    rows, orders = [], []

    for t in range(n):
        # 0) disruption onset: shipments still in transit (original arrival day >= d_start) are
        #    classified "in_transit"; each gets its one exposure draw. A hit moves its quantity
        #    from the old arrival day to the new one. Runs BEFORE today's arrivals are processed,
        #    so a shipment due exactly on d_start is eligible. on_order is NOT touched: the goods
        #    are still on their way, only later. Orders already delivered (arrival < d_start) are
        #    never modified.
        if disruption_on and t == d_start:
            for rec in orders:
                if rec["_arrival_day"] < t:
                    continue                                  # already arrived: not eligible
                rec["disruption_exposure"] = "in_transit"
                if supply_u[rec["_order_day"]] < d_prob:
                    delay = int(supply_len[rec["_order_day"]])
                    old_day, new_day = rec["_arrival_day"], rec["_arrival_day"] + delay
                    if old_day < n:                           # take it off its old arrival day
                        arrivals_by_day[old_day] -= rec["order_quantity"]
                        if arrivals_by_day[old_day] == 0:
                            del arrivals_by_day[old_day]
                    if new_day < n:                           # ... and schedule the revised one
                        arrivals_by_day[new_day] = arrivals_by_day.get(new_day, 0) + rec["order_quantity"]
                    rec.update(
                        supplier_delay_days=delay,
                        lead_time_days=rec["base_lead_time_days"] + delay,
                        arrival_date=dates[0] + pd.Timedelta(days=new_day),
                        arrived_in_history=new_day < n,
                        _arrival_day=new_day,
                    )

        # 1) deliveries arriving today
        arrived = arrivals_by_day.pop(t, 0)
        stock += arrived
        on_order -= arrived

        # 2) consumption, limited by available stock
        need = int(requirement[t])
        used = min(need, stock)
        stock -= used
        unmet = need - used
        consumed_history.append(used)

        # 3) weekly review: place an order if inventory position is too low
        placed = 0
        if t % pol["review_period_days"] == 0:
            window = consumed_history[-hp["demand_estimate_window_days"]:]
            avg = float(np.mean(window)) if len(window) >= 7 else expected_daily
            position = stock + on_order
            if position < hp["reorder_point_days_cover"] * avg:
                place = True
                if hold_until is None and late_u[t] < hp["late_order_probability"]:
                    hold_until, hold_start = t + int(late_len[t]), t
                    place = False                      # simulated late ordering
                elif hold_until is not None and t < hold_until:
                    place = False
                if place:
                    raw_qty = hp["order_up_to_days_cover"] * avg - position
                    qty = int(math.ceil(raw_qty / moq) * moq)
                    base_lead = int(max(prc["min_lead_time_days"], round(lead_draw[t])))
                    # new order placed inside the window: same single draw, same delay range
                    exposure, delay = "none", 0
                    if disruption_on and d_start <= t < d_end:
                        exposure = "new_order"
                        if supply_u[t] < d_prob:
                            delay = int(supply_len[t])
                    lead = base_lead + delay                          # effective lead time
                    arrival_day = t + lead
                    if arrival_day < n:
                        arrivals_by_day[arrival_day] = arrivals_by_day.get(arrival_day, 0) + qty
                    on_order += qty
                    placed = qty
                    orders.append({
                        "order_id": f"PO-{len(orders) + 1:04d}",
                        "order_date": dates[t],
                        "order_quantity": qty,
                        "base_lead_time_days": base_lead,
                        "supplier_delay_days": delay,
                        "lead_time_days": lead,
                        "original_arrival_date": dates[t] + pd.Timedelta(days=base_lead),
                        "arrival_date": dates[t] + pd.Timedelta(days=lead),
                        "arrived_in_history": arrival_day < n,
                        "order_delay_days": 0 if hold_until is None else t - hold_start,
                        "disruption_exposure": exposure,
                        "data_source": "synthetic",
                        "_order_day": t,              # internal bookkeeping, dropped before returning
                        "_arrival_day": arrival_day,
                    })
                    hold_until = None
            else:
                hold_until = None

        rows.append({
            "date": dates[t],
            "raw_milk_received_l": round(float(raw_milk[t]), 1),
            "milk_available_l": round(float(milk_available[t]), 1),
            "market_demand_l": round(float(demand_l[t]), 1),
            "planner_forecast_l": round(float(forecast_l[t]), 1),
            "planned_production_l": round(float(plan[t]), 1),
            "attempted_production_l": round(float(attempted[t]), 1),
            "actual_production_l": round(used / (1 + waste) * vol, 1),
            "carton_requirement": need,
            "daily_consumption": used,
            "unmet_demand": unmet,
            "arrivals": arrived,
            "orders_placed_qty": placed,
            "on_order_end_of_day": on_order,
            "stock_end_of_day": stock,
            "demand_surge_flag": bool(surge_flag[t]),
            "scenario": scenario,
            "data_source": "synthetic",
        })

    return pd.DataFrame(rows), pd.DataFrame(orders, columns=ORDER_COLUMNS)


def save_dataset(daily, orders, out_dir: str, tag: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    daily.to_csv(out / f"daily_{tag}.csv", index=False)
    orders.to_csv(out / f"orders_{tag}.csv", index=False)


def load_dataset(out_dir: str, tag: str):
    out = Path(out_dir)
    daily = pd.read_csv(out / f"daily_{tag}.csv", parse_dates=["date"])
    orders_path = out / f"orders_{tag}.csv"
    present = pd.read_csv(orders_path, nrows=0).columns
    date_cols = [c for c in ("order_date", "original_arrival_date", "arrival_date") if c in present]
    orders = pd.read_csv(orders_path, parse_dates=date_cols)
    return daily, orders