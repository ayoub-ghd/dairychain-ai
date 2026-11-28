import numpy as np

from modules.procurement import recommend_order

F = np.full(60, 100.0)  # 100 cartons/day


def rec(stock, incoming=None, L=10, R=7, ss=300, moq=500, forecast=F):
    return recommend_order(stock, forecast, incoming or {}, L, R, ss, moq)


def test_quantity_matches_hand_calculation():
    # cover 17 days x 100 = 1700, + safety 300 = target 2000; position 1000 -> order 1000
    r = rec(1000)
    assert r["target"] == 2000
    assert r["order"] is True
    assert r["quantity"] == 1000


def test_quantity_is_rounded_up_to_moq():
    # target 2000 - position 1100 = 900 -> next multiple of 500 is 1000
    assert rec(1100)["quantity"] == 1000


def test_no_order_when_position_covers_target():
    r = rec(5000)
    assert r["order"] is False
    assert r["quantity"] == 0
    assert r["urgency"] == "none"


def test_orders_already_on_the_way_count():
    # 500 on hand + 1500 incoming = 2000 = target -> nothing to order
    assert rec(500, incoming={5: 1500})["order"] is False


def test_critical_when_shortage_cannot_be_avoided():
    # stock 3000, lead time 45: stockout on day 31 -> critical; need 52 x 100 = 5200
    r = recommend_order(3000, F, {}, 45, 7, 0, 500)
    assert r["risk_level"] == "critical"
    assert r["urgency"] == "critical"
    assert r["quantity"] == 2500
    assert any("WARNING" in s for s in r["explanation"])


def test_quantity_is_always_a_multiple_of_moq():
    for stock in (0, 123, 999, 1500, 1999):
        assert rec(stock, moq=500)["quantity"] % 500 == 0


def test_explanation_is_not_empty_and_mentions_human_approval():
    text = " ".join(rec(1000)["explanation"])
    assert "approves" in text