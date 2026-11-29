from __future__ import annotations

import pandas as pd

# Columns added with the supplier-disruption mechanism. Orders tables written before that change
# (older CSV files) do not have them, so the supplier checks are skipped for those tables.
SUPPLIER_COLUMNS = {"base_lead_time_days", "supplier_delay_days",
                    "original_arrival_date", "disruption_exposure"}


def validate(daily: pd.DataFrame, orders: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Run all checks. Returns a table with columns: check, passed, detail."""
    results = []

    def add(name: str, ok: bool, detail: str = "") -> None:
        results.append({"check": name, "passed": bool(ok), "detail": detail})

    initial = cfg["procurement"]["initial_stock_cartons"]
    moq = cfg["procurement"]["moq_cartons"]
    cap = cfg["production"]["capacity_cap_l"]

    add("no missing values", not daily.isna().any().any())
    add("dates are consecutive days",
        (daily["date"].diff().dropna() == pd.Timedelta(days=1)).all())
    add("stock never negative", (daily["stock_end_of_day"] >= 0).all())

    prev = daily["stock_end_of_day"].shift(1).fillna(initial)
    balance = prev + daily["arrivals"] - daily["daily_consumption"]
    bad = int((balance != daily["stock_end_of_day"]).sum())
    add("stock balance: stock(t) = stock(t-1) + arrivals - consumption", bad == 0,
        f"{bad} violating days")

    add("consumption + unmet = requirement",
        (daily["daily_consumption"] + daily["unmet_demand"]
         == daily["carton_requirement"]).all())
    add("unmet demand only when stock is empty",
        ((daily["unmet_demand"] == 0) | (daily["stock_end_of_day"] == 0)).all())

    got = orders.loc[orders["arrived_in_history"]].groupby("arrival_date")["order_quantity"].sum()
    expected = got.reindex(daily["date"], fill_value=0).to_numpy()
    add("arrivals match the orders table",
        (expected == daily["arrivals"].to_numpy()).all())

    pipeline = daily["orders_placed_qty"].cumsum() - daily["arrivals"].cumsum()
    add("on-order quantity is consistent",
        (pipeline == daily["on_order_end_of_day"]).all())

    add("order quantities are multiples of MOQ",
        (orders["order_quantity"] % moq == 0).all())
    add("lead times respect the minimum",
        (orders["lead_time_days"] >= cfg["procurement"]["min_lead_time_days"]).all())
    add("production within line capacity",
        ((daily["attempted_production_l"] <= cap + 1e-6)
         & (daily["actual_production_l"] <= cap + 1e-6)).all())

    # ---- Supplier disruption checks (SIMULATED mechanism; see generator.py and config.yaml)
    if SUPPLIER_COLUMNS <= set(orders.columns):
        sc = cfg["scenarios"]
        d_start = int(sc["supplier_disruption_start_day"])
        d_end = d_start + int(sc["supplier_disruption_duration_days"])    # window = [d_start, d_end)
        d_lo, d_hi = sc["supplier_disruption_delay_days"]
        scenario = daily["scenario"].iloc[0] if "scenario" in daily.columns else None

        day0 = daily["date"].iloc[0]
        order_day = (orders["order_date"] - day0).dt.days
        orig_day = (orders["original_arrival_date"] - day0).dt.days       # arrival BEFORE any delay
        arrival_day = (orders["arrival_date"] - day0).dt.days             # revised arrival
        base = orders["base_lead_time_days"]
        delay = orders["supplier_delay_days"]
        exposure = orders["disruption_exposure"]

        add("lead time = base lead time + supplier delay",
            (orders["lead_time_days"] == base + delay).all())
        add("original arrival = order date + base lead time",
            (orders["original_arrival_date"]
             == orders["order_date"] + pd.to_timedelta(base, unit="D")).all())
        # A shipment delayed twice would be shifted by more than its single recorded delay.
        add("revised arrival = original arrival + supplier delay (no double delay)",
            ((orders["arrival_date"] - orders["original_arrival_date"]).dt.days == delay).all())
        add("supplier delays are 0 or within the configured range",
            ((delay == 0) | delay.between(d_lo, d_hi)).all(),
            f"allowed {d_lo}-{d_hi} days")
        add("arrived_in_history matches the revised arrival date",
            (orders["arrived_in_history"] == (arrival_day < len(daily))).all())

        expected_exposure = pd.Series("none", index=orders.index)
        if scenario == "packaging_disruption":
            expected_exposure[(order_day < d_start) & (orig_day >= d_start)] = "in_transit"
            expected_exposure[(order_day >= d_start) & (order_day < d_end)] = "new_order"
        add("disruption exposure labels follow the eligibility rule",
            (exposure == expected_exposure).all(),
            f"scenario={scenario}, window = days {d_start}-{d_end - 1}")
        add("a supplier delay is only applied to an eligible shipment",
            ((delay == 0) | (exposure != "none")).all())
        add("shipments delivered before the disruption starts are never delayed",
            ((orig_day >= d_start) | (delay == 0)).all())
    else:
        add("supplier-disruption checks", True,
            "SKIPPED: legacy orders table without the supplier columns")

    add("every row is labelled synthetic",
        (daily["data_source"] == "synthetic").all()
        and (orders["data_source"] == "synthetic").all())

    return pd.DataFrame(results)