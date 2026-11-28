import numpy as np

from modules.simulation import (compare_policies, perfect_forecaster,
                                seasonal_naive_forecaster, simulate)


def make_cfg():
    return {
        "procurement": {"lead_time_mean_days": 10, "lead_time_std_days": 0, "min_lead_time_days": 5,
                        "moq_cartons": 1000, "initial_stock_cartons": 15000},
        "policy": {"service_level": 0.95, "review_period_days": 7,
                   "asis_order_trigger_days_of_cover": 5},
        "history_policy": {"order_up_to_days_cover": 30, "demand_estimate_window_days": 28,
                           "late_order_probability": 0.0, "late_order_delay_days": [7, 21]},
    }


REQ = np.full(200, 1000)  # constant demand: 1000 cartons/day


def test_stock_balance_and_no_negative_stock():
    cfg = make_cfg()
    for policy in ("as_is", "to_be"):
        d, _ = simulate(REQ, cfg, policy)
        prev = d["stock_end_of_day"].shift(1).fillna(cfg["procurement"]["initial_stock_cartons"])
        assert ((prev + d["arrivals"] - d["consumption"]) == d["stock_end_of_day"]).all()
        assert (d["stock_end_of_day"] >= 0).all()
        assert ((d["consumption"] + d["unmet"]) == d["requirement"]).all()


def test_orders_are_multiples_of_moq():
    d, _ = simulate(REQ, make_cfg(), "to_be")
    placed = d.loc[d["order_placed"] > 0, "order_placed"]
    assert len(placed) > 0
    assert (placed % 1000 == 0).all()


def test_runs_are_reproducible():
    a = simulate(REQ, make_cfg(), "to_be", seed=3)[1]
    b = simulate(REQ, make_cfg(), "to_be", seed=3)[1]
    assert a == b


def test_late_ordering_policy_stocks_out_and_forecast_policy_does_not():
    cfg = make_cfg()
    _, as_is = simulate(REQ, cfg, "as_is")
    _, to_be = simulate(REQ, cfg, "to_be")
    assert as_is["stockout_days"] > 0
    assert to_be["stockout_days"] == 0


def test_forecaster_uses_only_the_past():
    rng = np.random.default_rng(0)
    req = rng.integers(900, 1100, 200)
    changed = req.copy()
    changed[101:] = 5000                      # alter the FUTURE after origin t = 100
    a = seasonal_naive_forecaster(req, 100)
    b = seasonal_naive_forecaster(changed, 100)
    assert np.array_equal(a, b)
    assert len(a) == 60


def test_perfect_forecaster_returns_true_future_and_pads_at_the_end():
    req = np.arange(100, dtype=float) + 1
    assert list(perfect_forecaster(req, 10, 5)) == [12, 13, 14, 15, 16]
    assert len(perfect_forecaster(req, 95, 60)) == 60


def test_compare_table_is_labelled_synthetic_and_has_both_policies():
    table = compare_policies({"normal": REQ}, make_cfg(), seeds=range(2), asis_triggers=(5,))
    assert set(table["data_source"]) == {"synthetic"}
    assert any(p.startswith("AS-IS") for p in table["policy"])
    assert any(p.startswith("TO-BE") for p in table["policy"])


def test_moving_average_uses_only_the_past_and_is_flat():
    from modules.simulation import moving_average_forecaster
    rng = np.random.default_rng(1)
    req = rng.integers(900, 1100, 200)
    changed = req.copy()
    changed[101:] = 9000
    a = moving_average_forecaster(req, 100)
    assert np.array_equal(a, moving_average_forecaster(changed, 100))
    assert len(set(a)) == 1


def test_compare_forecasters_has_one_row_per_forecaster():
    from modules.simulation import compare_forecasters, moving_average_forecaster
    table = compare_forecasters({"normal": REQ}, make_cfg(),
                                {"moving average": moving_average_forecaster,
                                 "perfect (benchmark)": perfect_forecaster}, seeds=range(2))
    assert list(table["forecaster"]) == ["moving average", "perfect (benchmark)"]
    assert set(table["data_source"]) == {"synthetic"}