from __future__ import annotations

import pandas as pd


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
    add("production respects line capacity AND available milk",
        (daily["attempted_production_l"] <= daily["milk_available_l"] + 0.1).all())
    add("production within line capacity",
        ((daily["attempted_production_l"] <= cap + 1e-6)
         & (daily["actual_production_l"] <= cap + 1e-6)).all())

    # ---- supplier delay logic
    add("lead time = base lead time + supplier delay",
        (orders["lead_time_days"] == orders["base_lead_time_days"] + orders["supplier_delay_days"]).all())
    sc = cfg["scenarios"]
    dlo, dhi = sc["supplier_disruption_delay_days"]
    delayed = orders[orders["supplier_delay_days"] > 0]
    scenario = daily["scenario"].iloc[0]
    w0 = sc["supplier_disruption_start_day"]
    w1 = w0 + sc["supplier_disruption_duration_days"]
    placed_day = (delayed["order_date"] - daily["date"].iloc[0]).dt.days
    open_in_window = (placed_day < w1) & (placed_day + delayed["base_lead_time_days"] >= w0)
    add("supplier delays only exist in packaging_disruption, on orders open during its window",
        len(delayed) == 0 or (scenario == "packaging_disruption" and bool(open_in_window.all())),
        f"{len(delayed)} delayed orders")
    visible = (delayed["supplier_delay_visible_from"] - daily["date"].iloc[0]).dt.days
    add("a delay is never visible before the disruption starts or before the order exists",
        bool(((visible >= w0) & (delayed["supplier_delay_visible_from"] >= delayed["order_date"])).all())
        if len(delayed) else True)
    add("supplier delays stay within the configured range",
        bool(delayed["supplier_delay_days"].between(dlo, dhi).all()) if len(delayed) else True)

    add("every row is labelled synthetic",
        (daily["data_source"] == "synthetic").all()
        and (orders["data_source"] == "synthetic").all())

    return pd.DataFrame(results)