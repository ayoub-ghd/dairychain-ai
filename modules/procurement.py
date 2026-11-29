"""
Procurement recommendation (TO-BE). The machine learning model only supplies the demand forecast;
everything below is transparent arithmetic and rules. The system RECOMMENDS, a human APPROVES.
ALL INPUTS AND RESULTS ARE SIMULATED.

(R, s, S) policy, checked every review day t:
  position = stock + cartons on order that are expected to arrive within L + R days
  if position < s :  order  S - position  (rounded up to the MOQ)      s = D_P + SS,  S = s + batch_days * dbar
An order that the supplier has confirmed will arrive later than L + R (a delayed shipment) does not
count towards the position, so a known supplier delay makes the next order come earlier.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from modules.inventory import (days_of_coverage, reorder_point, round_up_to_moq, safety_stock,
                               service_level_to_z)
from modules.shortage_detection import Risk, classify_risk, project_stock


@dataclass
class PolicyParams:
    z: float
    service_level: float
    review: int
    lead_mean: int
    lead_std: float
    batch_days: int
    moq: int
    prior_cv: float
    use_supplier_delay_info: bool

    @classmethod
    def from_config(cls, cfg: dict) -> "PolicyParams":
        pol, prc = cfg["policy"], cfg["procurement"]
        return cls(z=service_level_to_z(pol["service_level"]), service_level=pol["service_level"],
                   review=pol["review_period_days"], lead_mean=int(round(prc["lead_time_mean_days"])),
                   lead_std=float(prc["lead_time_std_days"]), batch_days=pol["batch_days_of_cover"],
                   moq=prc["moq_cartons"], prior_cv=pol["forecast_error_prior_cv"],
                   use_supplier_delay_info=bool(pol["use_supplier_delay_info"]))


@dataclass
class Recommendation:
    day: int
    order_quantity: int
    risk: Risk
    stock: int
    position: float
    reorder_point: float
    safety_stock: float
    order_up_to: float
    expected_demand_protection: float
    days_of_cover: float
    sigma_rel: float
    explanation: list[str] = field(default_factory=list)


def arrival_offsets(open_orders: list[dict], t: int, params: PolicyParams) -> dict[int, float]:
    """
    When does each open order arrive, FROM THE BUYER'S POINT OF VIEW (no look-ahead)?
      confirmed date   only if the supplier has announced a delay (and use_supplier_delay_info is on)
      otherwise        expected date = order day + mean lead time (never earlier than tomorrow)
    """
    out: dict[int, float] = {}
    for o in open_orders:
        if params.use_supplier_delay_info and o["confirmed_arrival_day"] is not None:
            day = o["confirmed_arrival_day"]
        else:
            day = o["expected_arrival_day"]
        k = max(int(day) - t, 1)
        out[k] = out.get(k, 0.0) + o["qty"]
    return out


def recommend(t: int, stock: int, open_orders: list[dict], forecast, params: PolicyParams,
              sigma_rel: float) -> Recommendation:
    L, R = params.lead_mean, params.review
    P = L + R
    f = np.asarray(forecast, dtype=float)
    if len(f) < P:
        raise ValueError(f"need a forecast of at least {P} days, got {len(f)}")
    d_p = float(f[:P].sum())
    dbar = d_p / P
    ss = safety_stock(params.z, sigma_rel * d_p, dbar, params.lead_std)
    s = reorder_point(d_p, ss)
    big_s = s + params.batch_days * dbar

    arrivals = arrival_offsets(open_orders, t, params)
    counted = sum(q for k, q in arrivals.items() if k <= P)
    late = sum(q for k, q in arrivals.items() if k > P)
    position = stock + counted

    qty = round_up_to_moq(big_s - position, params.moq) if position < s else 0
    path = project_stock(stock, f[:P], arrivals)
    risk = classify_risk(path, L, R, ss)
    cover = days_of_coverage(stock, f)

    why = [f"forecast demand over the next {P} days (lead time {L} + review {R}): {d_p:,.0f} cartons",
           f"safety stock {ss:,.0f} (service level {params.service_level:.0%}, forecast error "
           f"{sigma_rel:.1%}, lead-time std {params.lead_std:g} d) -> reorder point {s:,.0f}",
           f"position = stock {stock:,} + arriving within {P} d {counted:,.0f} = {position:,.0f}"]
    if late:
        why.append(f"{late:,.0f} cartons on order are confirmed to arrive after day {P}: not counted")
    if qty:
        why.append(f"position < reorder point -> order {qty:,} (up to {big_s:,.0f}, rounded to MOQ)")
    else:
        why.append("position >= reorder point -> no order needed today")
    if risk.first_stockout_day is not None:
        why.append(f"projected stock-out in {risk.first_stockout_day} days if nothing new arrives")
    why.append(f"stock covers {cover:.0f} days of forecast demand")
    return Recommendation(t, qty, risk, stock, position, s, ss, big_s, d_p, cover, sigma_rel, why)


class TOBEPolicy:
    """TO-BE ordering policy for modules.simulation.simulate (it only recommends; here the buyer applies it)."""
    name = "to_be"

    def __init__(self, cfg: dict, forecasts: dict[int, np.ndarray]):
        self.params = PolicyParams.from_config(cfg)
        self.forecasts = forecasts           # origin day -> forecast of the next days (out-of-sample)
        self.log: list[Recommendation] = []

    def _sigma_rel(self, t: int, req_history) -> float:
        """Relative error of past 52-day forecast totals that are ALREADY OBSERVED (origins <= t - P)."""
        P = self.params.lead_mean + self.params.review
        errs = []
        for o, f in self.forecasts.items():
            if o + P <= t:
                actual = float(np.sum(req_history[o + 1:o + 1 + P]))
                errs.append((float(f[:P].sum()) - actual) / actual)
        if len(errs) < 4:
            return self.params.prior_cv
        return max(float(np.sqrt(np.mean(np.square(errs)))), 0.02)

    def decide(self, t: int, state):
        f = self.forecasts.get(t)
        if f is None:
            return None
        rec = recommend(t, state.stock, state.open_orders, f, self.params,
                        self._sigma_rel(t, state.requirement_history))
        self.log.append(rec)
        return (rec.order_quantity, 0) if rec.order_quantity > 0 else None