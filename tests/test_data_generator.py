import numpy as np
import pandas as pd

from data_generation.calendar_events import calendar_features
from data_generation.generator import SCENARIOS, generate_dataset, load_config
from data_generation.planning import planner_forecast
from data_generation.validator import validate


def _cfg():
    return load_config("config.yaml")


def test_all_validation_checks_pass_in_every_scenario():
    cfg = _cfg()
    for scenario in SCENARIOS:
        daily, orders = generate_dataset(cfg, scenario=scenario)
        report = validate(daily, orders, cfg)
        assert report["passed"].all(), report[~report["passed"]]


def test_same_seed_gives_same_data():
    cfg = _cfg()
    a, _ = generate_dataset(cfg)
    b, _ = generate_dataset(cfg)
    pd.testing.assert_frame_equal(a, b)


def test_surge_increases_carton_requirement_in_window():
    cfg = _cfg()
    s = cfg["scenarios"]
    lo, hi = s["surge_start_day"], s["surge_start_day"] + s["surge_duration_days"]
    normal, _ = generate_dataset(cfg, scenario="normal")
    surge, _ = generate_dataset(cfg, scenario="scheduled_surge")
    assert (surge["carton_requirement"].iloc[lo:hi].sum()
            > normal["carton_requirement"].iloc[lo:hi].sum())
    assert surge["demand_surge_flag"].sum() == s["surge_duration_days"]


def test_validator_catches_a_tampered_stock_value():
    cfg = _cfg()
    daily, orders = generate_dataset(cfg)
    daily.loc[100, "stock_end_of_day"] += 12345
    assert not validate(daily, orders, cfg)["passed"].all()


def test_planner_never_sees_demand_after_the_planning_date():
    """plan(t) is made 28 days ahead: changing demand on days > t-28 must not change forecast(t)."""
    cfg = _cfg()
    lead = cfg["production"]["plan_horizon_days"]
    dates = pd.date_range("2022-01-01", periods=300, freq="D")
    rng = np.random.default_rng(0)
    demand = 45000 + rng.normal(0, 3000, 300)
    zeros = np.zeros(300)
    base = planner_forecast(demand, dates, zeros, zeros, cfg)
    t = 200
    changed = demand.copy()
    changed[t - lead + 1:] *= 3.0                    # everything the planner must NOT see
    new = planner_forecast(changed, dates, zeros, zeros, cfg)
    assert new[t] == base[t]


def test_calendar_features_use_dates_only():
    cfg = _cfg()
    dates = pd.date_range("2024-03-01", "2024-04-30", freq="D")
    f = calendar_features(dates, cfg["market_demand"]["events"])
    assert f.loc["2024-03-20", "in_observance"] == 1
    assert f.loc["2024-03-01", "to_observance"] == 10
    assert f.loc["2024-04-15", "since_observance"] == 6


def test_unknown_scenario_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        generate_dataset(_cfg(), scenario="typo")


def test_scheduled_and_unexpected_surge_have_identical_demand_but_different_planner_knowledge():
    cfg = _cfg()
    s = cfg["scenarios"]
    lo, lead = s["surge_start_day"], cfg["production"]["plan_horizon_days"]
    normal, _ = generate_dataset(cfg, scenario="normal")
    sched, _ = generate_dataset(cfg, scenario="scheduled_surge")
    unexp, _ = generate_dataset(cfg, scenario="unexpected_surge")
    # same real demand in both surge scenarios, and it really is higher than normal inside the window
    pd.testing.assert_series_equal(sched["market_demand_l"], unexp["market_demand_l"])
    win = slice(lo, lo + s["surge_duration_days"])
    assert sched["market_demand_l"].iloc[win].sum() > 1.2 * normal["market_demand_l"].iloc[win].sum()
    # planner knowledge: scheduled plans the surge ahead; unexpected cannot see it in the first
    # `lead` days (its forecast equals the normal scenario's), because it only learns from past demand
    early = slice(lo, lo + lead)
    pd.testing.assert_series_equal(unexp["planner_forecast_l"].iloc[early], normal["planner_forecast_l"].iloc[early])
    assert (sched["planner_forecast_l"].iloc[early] > 1.15 * normal["planner_forecast_l"].iloc[early]).all()
    # ... but the plant then reacts to incoming orders, so cartons do rise in the unexpected case
    late = slice(lo + 10, lo + s["surge_duration_days"])
    assert unexp["carton_requirement"].iloc[late].sum() > 1.1 * normal["carton_requirement"].iloc[late].sum()


def test_demand_does_not_depend_on_the_scenario_unless_a_surge_is_applied():
    cfg = _cfg()
    a, _ = generate_dataset(cfg, scenario="normal")
    b, _ = generate_dataset(cfg, scenario="packaging_disruption")
    pd.testing.assert_series_equal(a["market_demand_l"], b["market_demand_l"])


def test_packaging_disruption_changes_delivery_times_but_not_demand_or_production():
    import copy
    cfg = copy.deepcopy(_cfg())
    cfg["scenarios"]["supplier_disruption_probability"] = 1.0   # remove luck: every exposed order is hit
    sc = cfg["scenarios"]
    lo, hi = sc["supplier_disruption_delay_days"]
    w0, w1 = sc["supplier_disruption_start_day"], sc["supplier_disruption_start_day"] + sc["supplier_disruption_duration_days"]
    normal, o_n = generate_dataset(cfg, scenario="normal")
    disr, o_d = generate_dataset(cfg, scenario="packaging_disruption")
    # everything on the demand / milk / production side is bit-for-bit identical
    for col in ("market_demand_l", "raw_milk_received_l", "planned_production_l",
                "attempted_production_l", "carton_requirement"):
        pd.testing.assert_series_equal(normal[col], disr[col])
    # normal never has a supplier delay
    assert (o_n["supplier_delay_days"] == 0).all()
    # with probability 1, EVERY order that is open during the window is delayed (including shipments
    # already in transit when it starts), and no other order is
    placed_day = (o_d["order_date"] - disr["date"].iloc[0]).dt.days
    exposed = (placed_day < w1) & (placed_day + o_d["base_lead_time_days"] >= w0)
    assert exposed.sum() > 0
    assert (o_d.loc[exposed, "supplier_delay_days"].between(lo, hi)).all()
    assert (o_d.loc[~exposed, "supplier_delay_days"] == 0).all()
    assert (placed_day[exposed] < w0).any()          # at least one order was already in transit
    # lead time is the sum of its two parts, and arrivals use the effective lead time
    assert (o_d["lead_time_days"] == o_d["base_lead_time_days"] + o_d["supplier_delay_days"]).all()
    assert (o_d["arrival_date"] == o_d["order_date"] + pd.to_timedelta(o_d["lead_time_days"], unit="D")).all()
    # a delay is not visible before the disruption starts
    vis = o_d.loc[exposed, "supplier_delay_visible_from"]
    assert (vis >= disr["date"].iloc[w0]).all()
    # common random numbers: an order placed on the same day has the same BASE lead time in both
    both = o_n.merge(o_d, on="order_date", suffixes=("_n", "_d"))
    assert len(both) > 0
    assert (both["base_lead_time_days_n"] == both["base_lead_time_days_d"]).all()
    # the delays make packaging worse, not better
    assert disr["unmet_demand"].sum() >= normal["unmet_demand"].sum()


def test_packaging_disruption_with_the_default_probability_affects_some_orders():
    cfg = _cfg()
    _, orders = generate_dataset(cfg, scenario="packaging_disruption")
    assert orders["supplier_disrupted"].sum() >= 1