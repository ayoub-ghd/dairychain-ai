import numpy as np
import pandas as pd
import pytest

from data_generation.generator import generate_dataset, generate_exogenous, load_config
from modules.evaluation import (matched_stock_stockouts, policy_names, recovery_days, run_one,
                                window_kpis)


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


def test_recovery_days_hand_example():
    # requirement 100/day, recovery target = 2 days of cover = 200 cartons
    stock = [0, 0, 50, 120, 250, 300]
    daily = pd.DataFrame({"unmet_demand": [10, 5, 0, 0, 0, 0], "carton_requirement": [100] * 6,
                          "stock_end_of_day": stock})
    assert recovery_days(daily, 0, 6, 2) == 3.0                 # last stock-out day 1; stock >= 200 on day 4
    assert np.isnan(recovery_days(daily.assign(unmet_demand=0), 0, 6, 2))


def test_matched_stock_interpolation():
    assert matched_stock_stockouts([1.0, 2.0, 3.0], [30, 10, 0], 1.5) == pytest.approx(20.0)
    assert matched_stock_stockouts([1.0, 2.0], [30, 10], 5.0) == 10.0       # clamped, never extrapolated


def test_kpis_count_only_the_evaluation_window(cfg):
    daily, orders = generate_dataset(cfg, scenario="packaging_disruption")
    lo, hi = cfg["forecasting"]["train_days"], len(daily) - 60
    k = window_kpis(daily, orders, lo, hi, cfg)
    w = daily.iloc[lo:hi]
    assert k["stockout_days"] == int((w["unmet_demand"] > 0).sum())
    assert k["unmet_cartons"] == int(w["unmet_demand"].sum())
    assert 0 <= k["fill_rate_%"] <= 100
    assert k["affected_supplier_orders"] == int(orders["supplier_disrupted"].sum())


def test_retuned_as_is_with_unchanged_parameters_equals_the_plain_history(cfg):
    """The 'current' AS-IS arm must be exactly the dataset's AS-IS run (no hidden difference)."""
    exo = generate_exogenous(cfg, "normal")
    n, lo = exo["n"], cfg["forecasting"]["train_days"]
    perfect = {t: exo["requirement"][t + 1:t + 61].astype(float)
               for t in range(lo, n - 60) if t % cfg["policy"]["review_period_days"] == 0}
    rows = run_one(cfg, "normal", cfg["project"]["random_seed"], lookup=perfect)
    names = policy_names(cfg)
    r = next(x for x in rows if x["policy"] == names["asis_current"])
    daily, orders = generate_dataset(cfg, scenario="normal")
    assert r["stockout_days"] == window_kpis(daily, orders, lo, n - 60, cfg)["stockout_days"]
    assert {x["policy"] for x in rows} >= {names["asis_current"], names["tobe_headline"], names["control"]}