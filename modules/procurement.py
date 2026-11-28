"""
Procurement recommendation: how much to order, how urgent it is, and WHY.

SIMULATED assumptions only. Decision support: a human approves the recommendation.

Order-up-to rule (weekly review):
    target   = expected demand over (lead time + review period) + safety stock
    position = stock on hand + orders already on the way
    order    = target - position, rounded UP to a multiple of the MOQ (0 if not positive)
"""
from __future__ import annotations

import math

import numpy as np

from modules.shortage_detection import detect_shortage

_URGENCY = {"critical": "critical", "high": "urgent", "medium": "normal", "low": "routine"}


def recommend_order(stock: float, forecast, incoming: dict[int, float] | None,
                    lead_time_days: float, review_period_days: int,
                    safety_stock_qty: float, moq: int) -> dict:
    forecast = np.asarray(forecast, dtype=float)
    incoming = incoming or {}
    on_order = float(sum(incoming.values()))
    position = float(stock) + on_order

    cover_days = int(math.ceil(lead_time_days + review_period_days))
    need = float(forecast[:cover_days].sum())
    short_horizon = len(forecast) < cover_days
    target = need + safety_stock_qty

    raw = target - position
    quantity = int(math.ceil(raw / moq) * moq) if raw > 0 else 0
    order = quantity > 0

    shortage = detect_shortage(stock, forecast, incoming, lead_time_days,
                               safety_stock_qty, review_period_days)
    risk = shortage["risk_level"]
    urgency = _URGENCY[risk] if order else "none"

    why = [
        f"Stock on hand is {stock:,.0f} cartons and {on_order:,.0f} are already on order "
        f"(position {position:,.0f}).",
        f"Expected demand over the next {cover_days} days (lead time {lead_time_days:g} + "
        f"review period {review_period_days}) is {need:,.0f} cartons; safety stock is "
        f"{safety_stock_qty:,.0f}, so the target is {target:,.0f}.",
    ]
    if order:
        why.append(f"Target {target:,.0f} minus position {position:,.0f} = {raw:,.0f}; "
                   f"rounded up to the minimum order quantity ({moq:,}) gives {quantity:,} cartons.")
    else:
        why.append("The position already covers the target, so no order is needed at this review.")

    s_day, deadline = shortage["stockout_day"], shortage["order_deadline_days"]
    if risk == "critical":
        why.append(f"WARNING: stock is projected to run out in {s_day} days, before an order placed "
                   f"today could arrive (lead time {lead_time_days:g} days). A shortage cannot be "
                   f"fully avoided with a normal order.")
    elif risk == "high":
        why.append(f"Stock is projected to run out in {s_day} days. An order must be placed within "
                   f"{deadline:g} days to arrive in time, so it should not wait for the next review.")
    elif risk == "medium" and s_day is not None:
        why.append(f"Stock is projected to run out in {s_day} days; there are {deadline:g} days left "
                   f"to place an order that arrives in time.")
    elif risk == "medium":
        why.append("Stock is projected to fall below the safety level within the horizon.")
    else:
        why.append("No stockout or safety-stock breach is projected in the forecast horizon.")
    if short_horizon:
        why.append("Note: the forecast is shorter than lead time + review period, so demand is underestimated.")
    why.append("This is a recommendation based on simulated data and a forecast. A manager approves the decision.")

    return {
        "order": order, "quantity": quantity, "urgency": urgency, "risk_level": risk,
        "stockout_day": s_day, "order_deadline_days": deadline,
        "position": position, "target": target, "need_over_cover": need,
        "explanation": why,
    }