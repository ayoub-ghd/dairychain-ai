import math

import pytest

from modules.inventory import days_of_coverage, reorder_point, safety_stock, z_value


def test_days_of_coverage():
    assert days_of_coverage(3000, 100) == 30
    assert days_of_coverage(3000, 0) == math.inf


def test_z_value_95_percent():
    assert z_value(0.95) == pytest.approx(1.645, abs=0.001)


def test_reorder_point_without_variability_is_demand_times_lead_time():
    # hand calculation: 100 per day x 10 days = 1000, no safety stock needed
    ss = safety_stock(z=1.65, lead_time_mean=10, demand_mean=100, demand_std=0, lead_time_std=0)
    assert ss == 0
    assert reorder_point(100, 10, ss) == 1000


def test_safety_stock_with_variability_hand_calculation():
    # d=100, sigma_d=20, L=10, sigma_L=2, z=1.65
    # sqrt(10*20^2 + 100^2*2^2) = sqrt(4000 + 40000) = sqrt(44000) = 209.76
    # 1.65 * 209.76 = 346.1
    ss = safety_stock(1.65, 10, 100, 20, 2)
    assert ss == pytest.approx(346.1, abs=0.1)
    assert reorder_point(100, 10, ss) == pytest.approx(1346.1, abs=0.1)


def test_more_lead_time_variability_means_more_safety_stock():
    low = safety_stock(1.65, 10, 100, 20, 1)
    high = safety_stock(1.65, 10, 100, 20, 4)
    assert high > low