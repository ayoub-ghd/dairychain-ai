import copy
import math

import numpy as np
import pytest

from data_generation.generator import generate_exogenous, load_config
from modules.inventory import days_of_coverage, reorder_point, round_up_to_moq, safety_stock, service_level_to_z
from modules.procurement import PolicyParams, TOBEPolicy, arrival_offsets, recommend
from modules.shortage_detection import classify_risk, project_stock
from modules.simulation import HistoryPolicy, SwitchPolicy, simulate


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


# ---------------------------------------------------------------- inventory formulas
def test_service_level_factor():
    assert service_level_to_z(0.95) == pytest.approx(1.6449, abs=1e-3)
    assert service_level_to_z(0.50) == pytest.approx(0.0, abs=1e-12)


def test_safety_stock_hand_calculation():
    # z=1.645, lead time 10 days, daily demand std 20, mean 100/day, lead-time std 2 days:
    # SS = z * sqrt(L*sigma_d^2 + (dbar*sigma_L)^2) = 1.645 * sqrt(10*400 + 200^2) = 1.645 * 209.76 = 345.06
    sigma_total = 20 * math.sqrt(10)
    assert safety_stock(1.645, sigma_total, 100, 2) == pytest.approx(345.06, abs=0.01)


def test_reorder_point_is_demand_plus_safety_stock():
    assert reorder_point(5200, 345.0) == 5545.0


def test_moq_rounding_goes_up_never_down():
    assert round_up_to_moq(1, 200_000) == 200_000
    assert round_up_to_moq(400_000, 200_000) == 400_000
    assert round_up_to_moq(400_001, 200_000) == 600_000


def test_days_of_coverage():
    assert days_of_coverage(250, [100] * 5) == pytest.approx(2.5)
    assert days_of_coverage(10_000, [100] * 5) == 5.0        # beyond the horizon


# ---------------------------------------------------------------- shortage detection
def test_projection_and_risk_levels():
    f = np.full(52, 100.0)
    # stock 6000, nothing arrives: stock-out on day 61 (beyond 52) -> not even MEDIUM when SS is small
    assert classify_risk(project_stock(6000, f, {}), 45, 7, 100).level == "LOW"
    # stock 5300: min projected stock after 52 days is 100 -> below SS=500 -> MEDIUM
    assert classify_risk(project_stock(5300, f, {}), 45, 7, 500).level == "MEDIUM"
    # stock 5000: runs out on day 51, i.e. between L=45 and L+R=52 -> HIGH (order needed now)
    risk = classify_risk(project_stock(5000, f, {}), 45, 7, 500)
    assert (risk.level, risk.first_stockout_day) == ("HIGH", 51)
    # stock 3000: runs out on day 31 < L: a new order cannot arrive in time -> CRITICAL
    assert classify_risk(project_stock(3000, f, {}), 45, 7, 500).level == "CRITICAL"
    # ... unless a shipment arrives on day 20
    assert classify_risk(project_stock(3000, f, {20: 4000}), 45, 7, 500).level != "CRITICAL"


# ---------------------------------------------------------------- procurement recommendation
def _params(cfg, **over):
    p = PolicyParams.from_config(cfg)
    for k, v in over.items():
        setattr(p, k, v)
    return p


def test_no_order_when_stock_is_ample_and_order_when_low(cfg):
    p = _params(cfg)
    f = np.full(60, 45_000.0)
    high = recommend(0, 6_000_000, [], f, p, 0.05)
    low = recommend(0, 1_000_000, [], f, p, 0.05)
    assert high.order_quantity == 0
    assert low.order_quantity > 0 and low.order_quantity % p.moq == 0
    assert low.risk.level in ("HIGH", "CRITICAL")
    assert any("order" in line for line in low.explanation)
    assert low.safety_stock > 0 and low.reorder_point > low.expected_demand_protection


def test_confirmed_late_shipment_is_not_counted_and_brings_the_order_forward(cfg):
    p = _params(cfg)
    f = np.full(60, 45_000.0)
    # 2.4M cartons on order, normally due on day 30, but the supplier has announced day 80
    late = [{"order_day": 0, "qty": 2_400_000, "expected_arrival_day": 45, "confirmed_arrival_day": 80}]
    normal = [{"order_day": 0, "qty": 2_400_000, "expected_arrival_day": 45, "confirmed_arrival_day": None}]
    stock = 1_800_000
    assert recommend(10, stock, normal, f, p, 0.05).order_quantity == 0
    assert recommend(10, stock, late, f, p, 0.05).order_quantity > 0
    # with the ASSUMPTION switched off the buyer does not know about the delay
    blind = _params(cfg, use_supplier_delay_info=False)
    assert recommend(10, stock, late, f, blind, 0.05).order_quantity == 0
    assert arrival_offsets(late, 10, blind) == {35: 2_400_000.0}
    assert arrival_offsets(late, 10, p) == {70: 2_400_000.0}


# ---------------------------------------------------------------- no look-ahead
def test_buyer_only_sees_a_supplier_delay_after_it_is_announced(cfg):
    c = copy.deepcopy(cfg)
    c["scenarios"]["supplier_disruption_probability"] = 1.0
    exo = generate_exogenous(c, "packaging_disruption")
    w0 = c["scenarios"]["supplier_disruption_start_day"]
    seen = []

    class Spy(HistoryPolicy):
        def decide(self, t, s):
            seen.extend((t, o["confirmed_arrival_day"]) for o in s.open_orders)
            return super().decide(t, s)

    simulate(exo, c, Spy(c, exo))
    assert any(conf is not None for _, conf in seen)                    # delays are announced at some point
    assert all(conf is None for t, conf in seen if t < w0)              # ... never before the window opens


def test_tobe_error_estimate_uses_only_observed_days(cfg):
    forecasts = {o: np.full(60, 45_000.0) for o in range(0, 700, 7)}
    pol = TOBEPolicy(cfg, forecasts)
    t = 400
    hist = np.full(1000, 46_000.0)
    a = pol._sigma_rel(t, hist)
    hist2 = hist.copy()
    hist2[t + 1:] *= 10                                                # the future must not matter
    assert pol._sigma_rel(t, hist2) == a


def test_tobe_policy_runs_in_the_simulator_and_keeps_a_log(cfg):
    exo = generate_exogenous(cfg, "normal")
    n, lo = exo["n"], cfg["forecasting"]["train_days"]
    perfect = {t: exo["requirement"][t + 1:t + 61].astype(float)
               for t in range(lo, n - 60) if t % cfg["policy"]["review_period_days"] == 0}
    pol = TOBEPolicy(cfg, perfect)
    daily, orders = simulate(exo, cfg, SwitchPolicy(HistoryPolicy(cfg, exo), pol, lo))
    assert len(pol.log) == len(perfect)
    assert all(r.order_quantity % cfg["procurement"]["moq_cartons"] == 0 for r in pol.log)
    # identical history before the switch
    base, _ = simulate(exo, cfg, HistoryPolicy(cfg, exo))
    np.testing.assert_array_equal(base["stock_end_of_day"].iloc[:lo], daily["stock_end_of_day"].iloc[:lo])