import copy

import numpy as np
import pandas as pd
import pytest

from data_generation.generator import generate_dataset, generate_exogenous, load_config
from forecasting.baselines import seasonal_naive_forecast
from modules.evaluation import (ApprovalDelay, config_fingerprint, days_below_cover, forecast_lookup,
                                naive_lookup, paired, policy_names, run_all, run_one, stock_needed,
                                window_kpis)


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


def _perfect(cfg, exo):
    n, lo = exo["n"], cfg["forecasting"]["train_days"]
    return {t: exo["requirement"][t + 1:t + 61].astype(float)
            for t in range(lo, n - 60) if t % cfg["policy"]["review_period_days"] == 0}


def test_days_below_cover_hand_example():
    # requirement 100/day; cover 2 days = 200 cartons; days below: stock 0 and 50 -> 2
    daily = pd.DataFrame({"carton_requirement": [100] * 4, "stock_end_of_day": [0, 50, 250, 300]})
    assert days_below_cover(daily, 0, 4, 2) == 2
    assert days_below_cover(daily, 2, 4, 2) == 0           # window respected


def test_stock_needed_hand_example():
    rows = []
    for seed, (a, b) in enumerate([(100, 150), (120, 130)]):   # (to_be stock, as_is stock) reaching target
        rows += [dict(seed=seed, scenario="s", kind="to_be", stockout_days=1, avg_stock=a),
                 dict(seed=seed, scenario="s", kind="to_be", stockout_days=0, avg_stock=a + 50),
                 dict(seed=seed, scenario="s", kind="to_be", stockout_days=9, avg_stock=10),   # misses target
                 dict(seed=seed, scenario="s", kind="as_is", stockout_days=2, avg_stock=b),
                 dict(seed=seed, scenario="s", kind="as_is_nolate", stockout_days=2, avg_stock=b - 10)]
    t = stock_needed(pd.DataFrame(rows), 2, ["s"])
    paired_row = t[t["comparison"] == "to_be minus as_is (paired)"].iloc[0]
    assert paired_row["mean_stock_needed"] == pytest.approx(((100 - 150) + (120 - 130)) / 2)
    assert paired_row["seeds_reaching_target"] == 2


def test_paired_counts_ties_and_sign_test():
    def rows(policy, vals):
        return [dict(seed=i, scenario="s", policy=policy, stockout_days=v, avg_stock=100.0) for i, v in enumerate(vals)]
    raw = pd.DataFrame(rows("a", [1, 5, 3]) + rows("b", [4, 5, 2]))   # diffs: -3, 0, +1
    r = paired(raw, "s", "a", "b")
    assert (r["arm_better_in_seeds"], r["ties"], r["arm_worse_in_seeds"]) == (1, 1, 1)
    assert r["mean_diff_stockout_days"] == pytest.approx(-2 / 3)
    assert r["sign_test_p"] == pytest.approx(1.0)
    raw2 = pd.DataFrame(rows("a", [0, 0, 0]) + rows("b", [1, 1, 1]))
    assert paired(raw2, "s", "a", "b")["sign_test_p"] == pytest.approx(0.25)    # 3 of 3, two-sided


def test_kpis_count_only_the_evaluation_window(cfg):
    daily, orders = generate_dataset(cfg, scenario="packaging_disruption")
    lo, hi = cfg["forecasting"]["train_days"], len(daily) - 60
    k = window_kpis(daily, orders, lo, hi, cfg)
    w = daily.iloc[lo:hi]
    assert k["stockout_days"] == int((w["unmet_demand"] > 0).sum())
    assert k["unmet_cartons"] == int(w["unmet_demand"].sum())
    assert 0 <= k["fill_rate_%"] <= 100
    assert 0 <= k["days_below_cover"] <= hi - lo


def test_as_is_current_arm_equals_the_plain_history(cfg):
    exo = generate_exogenous(cfg, "normal")
    n, lo = exo["n"], cfg["forecasting"]["train_days"]
    rows = run_one(cfg, "normal", cfg["project"]["random_seed"], lookup=_perfect(cfg, exo),
                   naive=naive_lookup(cfg, exo, lo, n - 60))
    names = policy_names(cfg)
    r = next(x for x in rows if x["policy"] == names["asis_current"])
    daily, orders = generate_dataset(cfg, scenario="normal")
    assert r["stockout_days"] == window_kpis(daily, orders, lo, n - 60, cfg)["stockout_days"]
    got = {x["policy"] for x in rows}
    assert got >= {names[k] for k in ("asis_current", "asis_nolate_current", "control", "tobe_headline",
                                      "tobe_naive", "tobe_blind", "tobe_approval")}
    # no-late arm can only help the AS-IS buyer
    nolate = next(x for x in rows if x["policy"] == names["asis_nolate_current"])
    assert nolate["stockout_days"] <= r["stockout_days"]


def test_blind_equals_informed_outside_the_disruption(cfg):
    exo = generate_exogenous(cfg, "normal")
    rows = run_one(cfg, "normal", cfg["project"]["random_seed"], lookup=_perfect(cfg, exo),
                   naive=naive_lookup(cfg, exo, cfg["forecasting"]["train_days"], exo["n"] - 60))
    names = policy_names(cfg)
    a = next(x for x in rows if x["policy"] == names["tobe_headline"])
    b = next(x for x in rows if x["policy"] == names["tobe_blind"])
    assert a["stockout_days"] == b["stockout_days"] and a["unmet_cartons"] == b["unmet_cartons"]


def test_naive_lookup_equals_seasonal_naive(cfg):
    exo = generate_exogenous(cfg, "normal")
    lo = cfg["forecasting"]["train_days"]
    nl = naive_lookup(cfg, exo, lo, lo + 15)
    assert sorted(nl) == [t for t in range(lo, lo + 15) if t % 7 == 0]
    t = sorted(nl)[0]
    expected = seasonal_naive_forecast(exo["requirement"], t, cfg["forecasting"]["horizon_days"])
    np.testing.assert_allclose(nl[t], expected)


def test_approval_delay_wrapper(cfg):
    exo = generate_exogenous(cfg, "normal")

    class Always:
        def decide(self, t, s):
            return ("order", t)

    inner = Always()
    c0 = copy.deepcopy(cfg); c0["history_policy"]["late_order_probability"] = 0.0
    c1 = copy.deepcopy(cfg); c1["history_policy"]["late_order_probability"] = 1.0
    assert ApprovalDelay(inner, c0, exo).decide(5, None) == ("order", 5)     # p=0: transparent
    w = ApprovalDelay(inner, c1, exo)
    assert w.decide(5, None) is None                                          # p=1: held back
    until = w.hold_until
    assert until > 5
    assert w.decide(until - 1, None) is None
    assert w.decide(until, None) == ("order", until)                          # released on the due day


def test_forecast_lookup_does_not_use_the_future(cfg):
    """Changing requirement AFTER an origin must not change the forecasts made AT that origin."""
    c = copy.deepcopy(cfg)
    lo = c["forecasting"]["train_days"]
    exo = generate_exogenous(c, "normal")
    a = forecast_lookup(c, exo, lo, lo + 8, n_estimators=8)
    o = min(a)
    exo2 = dict(exo)
    req = exo["requirement"].copy()
    req[o + 1:] = (req[o + 1:] * 3 + 1000)
    exo2["requirement"] = req
    b = forecast_lookup(c, exo2, lo, lo + 8, n_estimators=8)
    np.testing.assert_allclose(a[o], b[o])


def test_config_fingerprint_and_stale_csv(cfg, tmp_path):
    base = config_fingerprint(cfg)
    c = copy.deepcopy(cfg); c["evaluation"]["n_replications"] = 3; c["evaluation"]["first_seed"] = 7
    assert config_fingerprint(c) == base                         # seed range does not change results
    c = copy.deepcopy(cfg); c["history_policy"]["late_order_probability"] = 0.3
    assert config_fingerprint(c) != base
    old = tmp_path / "old.csv"
    pd.DataFrame({"seed": [1], "scenario": ["normal"], "policy": ["x"]}).to_csv(old, index=False)
    with pytest.raises(ValueError, match="--fresh"):
        run_all(cfg, 1, old, ["normal"])
    other = tmp_path / "other.csv"
    pd.DataFrame({"seed": [1], "scenario": ["normal"], "policy": ["x"], "config_hash": ["zzz"]}).to_csv(other, index=False)
    with pytest.raises(ValueError, match="--fresh"):
        run_all(cfg, 1, other, ["normal"])