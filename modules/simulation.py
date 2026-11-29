"""
Generic packaging-inventory simulator. ALL INPUTS AND RESULTS ARE SIMULATED.

One loop, many policies. The world (cartons required each day, normal lead-time draws, supplier
disruption draws) is EXOGENOUS: it does not depend on stock or on the ordering policy. A policy only
decides WHEN and HOW MUCH to order. Running two policies on the same `exo` therefore compares them
in exactly the same world (common random numbers).

    stock(t) = stock(t-1) + arrivals(t) - consumption(t)       consumption = min(requirement, stock)

A policy is any object with   decide(self, t, state) -> None | (quantity, order_delay_days)
called once per review day, where `state` holds only what is known at the end of day t.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from modules.inventory import round_up_to_moq


@dataclass
class State:
    """What a policy may look at on day t (nothing from the future)."""
    t: int
    stock: int
    on_order: int
    consumed_history: list = field(default_factory=list)   # cartons actually consumed, days 0..t
    requirement_history: list = field(default_factory=list)  # cartons REQUIRED (incl. unfilled), days 0..t
    open_orders: list = field(default_factory=list)        # what the buyer knows about orders in transit


class HistoryPolicy:
    """
    AS-IS: the SIMULATED representation of today's behaviour (not an observed fact): weekly review,
    order when the inventory position falls below `reorder_point_days_cover` of the demand ESTIMATED
    FROM ACTUAL CONSUMPTION, and occasionally order late.
    """
    name = "as_is"

    def __init__(self, cfg: dict, exo: dict):
        self.hp = cfg["history_policy"]
        self.moq = cfg["procurement"]["moq_cartons"]
        self.late_u, self.late_len = exo["late_u"], exo["late_len"]
        self.expected_daily = exo["expected_daily"]
        self.hold_until, self.hold_start = None, 0

    def decide(self, t: int, s: State):
        hp = self.hp
        window = s.consumed_history[-hp["demand_estimate_window_days"]:]
        avg = float(np.mean(window)) if len(window) >= 7 else self.expected_daily
        position = s.stock + s.on_order
        if position >= hp["reorder_point_days_cover"] * avg:
            self.hold_until = None
            return None
        if self.hold_until is None and self.late_u[t] < hp["late_order_probability"]:
            self.hold_until, self.hold_start = t + int(self.late_len[t]), t
            return None                                           # simulated late ordering
        if self.hold_until is not None and t < self.hold_until:
            return None
        qty = round_up_to_moq(hp["order_up_to_days_cover"] * avg - position, self.moq)
        order_delay = 0 if self.hold_until is None else t - self.hold_start
        self.hold_until = None
        return qty, order_delay


def simulate(exo: dict, cfg: dict, policy) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run `policy` in the world `exo`. Returns (daily_df, orders_df)."""
    n, dates = exo["n"], exo["dates"]
    prc, pol = cfg["procurement"], cfg["policy"]
    sc = cfg["scenarios"]
    vol, waste = cfg["product"]["carton_volume_l"], cfg["product"]["waste_rate"]
    dis_lo = sc["supplier_disruption_start_day"]
    dis_hi = dis_lo + sc["supplier_disruption_duration_days"]

    stock, on_order = int(prc["initial_stock_cartons"]), 0
    arrivals_by_day: dict[int, int] = {}
    consumed_history: list[int] = []
    requirement_history: list[int] = []
    in_transit: list[dict] = []                              # orders placed and not yet arrived
    lead_mean = int(round(prc["lead_time_mean_days"]))
    rows, orders = [], []

    for t in range(n):
        arrived = arrivals_by_day.pop(t, 0)                  # 1) deliveries arriving today
        stock += arrived
        on_order -= arrived
        in_transit = [o for o in in_transit if o["arrival_day"] != t]

        need = int(exo["requirement"][t])                    # 2) consumption, limited by stock
        used = min(need, stock)
        stock -= used
        unmet = need - used
        consumed_history.append(used)
        requirement_history.append(need)

        placed = 0                                           # 3) weekly review
        if t % pol["review_period_days"] == 0:
            # what the buyer may know: the NORMAL expected arrival of each open order, and the revised
            # date only once the supplier has announced a delay (never before `delay_visible_day`)
            view = [{"order_day": o["order_day"], "qty": o["qty"],
                     "expected_arrival_day": o["order_day"] + lead_mean,
                     "confirmed_arrival_day": o["arrival_day"]
                     if o["delay_visible_day"] is not None and t >= o["delay_visible_day"] else None}
                    for o in in_transit]
            decision = policy.decide(t, State(t, stock, on_order, consumed_history,
                                              requirement_history, view))
            if decision is not None:
                qty, order_delay = decision
                base_lead = int(max(prc["min_lead_time_days"], round(exo["lead_draw"][t])))
                delay = 0
                # exposed = the order is open at some point of the disruption window
                exposed = t < dis_hi and t + base_lead >= dis_lo
                if exo["disruption_on"] and exposed and exo["dis_u"][t] < sc["supplier_disruption_probability"]:
                    delay = int(exo["dis_delay"][t])         # extra delay on top of the normal lead time
                lead = base_lead + delay
                arrival_day = t + lead
                if arrival_day < n:
                    arrivals_by_day[arrival_day] = arrivals_by_day.get(arrival_day, 0) + qty
                on_order += qty
                placed = qty
                in_transit.append({"order_day": t, "qty": qty, "arrival_day": arrival_day,
                                   "delay_visible_day": max(t, dis_lo) if delay > 0 else None})
                orders.append({
                    "order_id": f"PO-{len(orders) + 1:04d}",
                    "order_date": dates[t],
                    "order_quantity": qty,
                    "base_lead_time_days": base_lead,
                    "supplier_delay_days": delay,
                    "lead_time_days": lead,
                    "supplier_disrupted": delay > 0,
                    # when the delay becomes KNOWN (never before the disruption starts): later
                    # decision logic must not use it earlier than this date (no look-ahead)
                    "supplier_delay_visible_from": dates[max(t, dis_lo)] if delay > 0 else pd.NaT,
                    "arrival_date": dates[t] + pd.Timedelta(days=lead),
                    "arrived_in_history": arrival_day < n,
                    "order_delay_days": order_delay,
                    "data_source": "synthetic",
                })

        rows.append({
            "date": dates[t],
            "raw_milk_received_l": round(float(exo["raw_milk"][t]), 1),
            "milk_available_l": round(float(exo["milk_available"][t]), 1),
            "market_demand_l": round(float(exo["demand_l"][t]), 1),
            "planner_forecast_l": round(float(exo["forecast_l"][t]), 1),
            "planned_production_l": round(float(exo["plan"][t]), 1),
            "attempted_production_l": round(float(exo["attempted"][t]), 1),
            "actual_production_l": round(used / (1 + waste) * vol, 1),
            "carton_requirement": need,
            "daily_consumption": used,
            "unmet_demand": unmet,
            "arrivals": arrived,
            "orders_placed_qty": placed,
            "on_order_end_of_day": on_order,
            "stock_end_of_day": stock,
            "demand_surge_flag": bool(exo["surge_flag"][t]),
            "scenario": exo["scenario"],
            "data_source": "synthetic",
        })
    return pd.DataFrame(rows), pd.DataFrame(orders)


class SwitchPolicy:
    """Follow `first` until `switch_day`, then `second`: both arms of a comparison share the same history."""

    def __init__(self, first, second, switch_day: int):
        self.first, self.second, self.switch_day = first, second, switch_day

    def decide(self, t: int, state):
        return (self.first if t < self.switch_day else self.second).decide(t, state)