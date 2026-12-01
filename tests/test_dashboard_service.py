import numpy as np
import pytest

from dashboard import service
from data_generation.generator import generate_exogenous, load_config
from modules.evaluation import naive_lookup, policy_names, run_one


@pytest.fixture(scope="module")
def cfg():
    return load_config("config.yaml")


@pytest.fixture(scope="module")
def run(cfg):
    """A dashboard run with an injected (perfect) lookup, so the test is fast; same lookup used by run_one."""
    exo = generate_exogenous(cfg, "packaging_disruption", 42)
    lo, n = cfg["forecasting"]["train_days"], exo["n"]
    perfect = {t: exo["requirement"][t + 1:t + 61].astype(float)
               for t in range(lo, n - 60) if t % cfg["policy"]["review_period_days"] == 0}
    res = service.run_simulation(cfg, "packaging_disruption", 42, lookup=perfect)
    return res, perfect, naive_lookup(cfg, exo, lo, n - 60)


def test_dashboard_matches_the_evaluation_module(cfg, run):
    res, perfect, naive = run
    rows = run_one(cfg, "packaging_disruption", 42, lookup=perfect, naive=naive)
    names = policy_names(cfg)
    ref = {r["policy"]: r for r in rows}
    for key, name in (("as_is", names["asis_current"]), ("as_is_nolate", names["asis_nolate_current"]),
                      ("to_be", names["tobe_headline"])):
        k = res.arms[key].kpis
        assert k["stockout_days"] == ref[name]["stockout_days"]
        assert k["unmet_cartons"] == ref[name]["unmet_cartons"]
        assert k["avg_stock"] == pytest.approx(ref[name]["avg_stock"])
        assert k["days_below_cover"] == ref[name]["days_below_cover"]


def test_recommendations_and_helpers(cfg, run):
    res, _, _ = run
    day = service.default_review_day(cfg, res)
    assert day % 7 == 0 and day >= cfg["scenarios"]["surge_start_day"] and day in res.recs
    rec = res.recs[day]
    assert rec.explanation and rec.risk.level in ("LOW", "MEDIUM", "HIGH", "CRITICAL")
    fa = service.forecast_vs_actual(res, day, 52)
    assert len(fa["forecast"]) == len(fa["actual"]) == 60 and fa["wape_pct"] >= 0
    tr = service.orders_in_transit(cfg, res, day)
    assert list(tr.columns)[:2] == ["Order date", "Cartons"]
    assert (tr["Cartons"] > 0).all()
    cmp_df = service.arm_comparison(res)
    assert len(cmp_df) == 3 and {"Stock-out days", "Average stock (cartons)"} <= set(cmp_df.columns)


def test_orders_in_transit_hides_unannounced_delays(cfg, run):
    """A delay may be shown only from the day it is announced (no look-ahead)."""
    res, _, _ = run
    o = res.arms["to_be"].orders
    for day in sorted(res.recs)[:60]:
        tr = service.orders_in_transit(cfg, res, day)
        today = res.dates[day]
        for _, r in tr[tr["Confirmed arrival"].notna()].iterrows():
            row = o[o["order_date"].dt.date == r["Order date"]].iloc[0]
            assert row["supplier_delay_visible_from"] <= today


def test_saved_loaders(cfg, tmp_path):
    data, missing = service.load_saved(tmp_path)
    assert data == {} and len(missing) == 5
    data, missing = service.load_saved(__import__("pathlib").Path("outputs"))
    if not missing:
        lab = service.short_labels(cfg)
        sc = data["paired"]["scenario"].iloc[0]
        assert len(service.paired_for_display(data["paired"], sc, lab)) > 0
        assert len(service.arms_for_display(data["arms"], sc, lab)) > 0