import numpy as np

from modules.shortage_detection import detect_shortage, project_stock

F = np.full(60, 100.0)  # 100 cartons/day for 60 days


def test_projection_adds_arrivals_before_consumption():
    p = project_stock(1000, [100, 100, 100], {2: 500})
    assert list(p) == [900, 1300, 1200]


def test_no_alert_when_stock_is_enough():
    r = detect_shortage(10000, F, {}, lead_time_days=45)
    assert r["risk_level"] == "low"
    assert r["stockout_day"] is None


def test_alert_fires_before_the_stockout():
    # stock 4950, 100/day: day 49 -> +50, day 50 -> -50  => stockout on day 50
    r = detect_shortage(4950, F, {}, lead_time_days=45)
    assert r["stockout_day"] == 50
    assert r["order_deadline_days"] == 5      # 5 days left to order
    assert r["risk_level"] == "high"


def test_critical_when_order_cannot_arrive_in_time():
    r = detect_shortage(3000, F, {}, lead_time_days=45)   # stockout on day 31 < 45
    assert r["stockout_day"] == 31
    assert r["risk_level"] == "critical"


def test_medium_when_stockout_is_far_enough():
    r = detect_shortage(5950, F, {}, lead_time_days=20)   # stockout day 60, deadline 40
    assert r["stockout_day"] == 60
    assert r["risk_level"] == "medium"


def test_medium_when_only_safety_stock_is_breached():
    r = detect_shortage(6000, F, {}, lead_time_days=20, safety_stock_qty=500)
    assert r["stockout_day"] is None
    assert r["below_safety_day"] == 56
    assert r["risk_level"] == "medium"


def test_incoming_order_removes_the_risk():
    r = detect_shortage(3000, F, {20: 10000}, lead_time_days=45)
    assert r["risk_level"] == "low"