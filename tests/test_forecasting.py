import numpy as np
import pandas as pd
import pytest

from data_generation.generator import generate_dataset, load_config
from forecasting.baselines import moving_average_forecast, plan_naive_forecast, seasonal_naive_forecast
from forecasting.evaluation import mae, rmse, walk_forward, wape
from forecasting.features import build_rows, make_calendar, planned_cartons
from forecasting.model import DemandForecaster


@pytest.fixture(scope="module")
def data():
    cfg = load_config("config.yaml")
    daily, _ = generate_dataset(cfg)
    req = daily["carton_requirement"].to_numpy()
    plan = planned_cartons(daily["planned_production_l"], cfg)
    dates = pd.DatetimeIndex(daily["date"])
    return cfg, req, plan, dates


def test_metrics_on_a_hand_example():
    y, yhat = np.array([100.0, 200.0]), np.array([110.0, 180.0])
    assert mae(y, yhat) == 15.0
    assert rmse(y, yhat) == pytest.approx(np.sqrt(250.0))
    assert wape(y, yhat) == pytest.approx(30.0 / 300.0)


def test_vectorised_baselines_match_the_simple_loops(data):
    cfg, req, plan, dates = data
    o, H = 1200, 20
    rows = build_rows(req, plan, dates, [o], range(1, H + 1), 28).sort_values("h")
    np.testing.assert_allclose(rows["pred_moving_average"], moving_average_forecast(req, o, H))
    np.testing.assert_allclose(rows["pred_seasonal_naive"], seasonal_naive_forecast(req, o, H))
    np.testing.assert_allclose(rows["pred_plan_naive"], plan_naive_forecast(req, plan, o, H, 28))


def test_features_never_use_demand_after_the_origin(data):
    cfg, req, plan, dates = data
    o = 1200
    changed = req.astype(float).copy()
    changed[o + 1:] *= 5.0                              # the future the model must not see
    cal = make_calendar(dates, cfg)
    a = build_rows(req, plan, dates, [o], range(1, 61), 28, with_target=False, cal=cal)
    b = build_rows(changed, plan, dates, [o], range(1, 61), 28, with_target=False, cal=cal)
    pd.testing.assert_frame_equal(a, b)


def test_forecast_has_horizon_length_and_is_positive(data):
    cfg, req, plan, dates = data
    cal = make_calendar(dates, cfg)
    o = cfg["forecasting"]["train_days"] + 4
    model = DemandForecaster(cfg, n_estimators=10).fit(req, plan, dates, known_until=o, cal=cal)
    fc = model.forecast(req[: o + 1], plan, dates, o)
    assert len(fc) == cfg["forecasting"]["horizon_days"]
    assert (fc > 0).all()


def test_walk_forward_is_out_of_sample_and_time_ordered(data):
    cfg, req, plan, dates = data
    start = cfg["forecasting"]["train_days"]
    preds = walk_forward(cfg, req, plan, dates, start, start + 12, n_estimators=5, ablation=False)
    assert preds["origin"].min() == start and preds["origin"].max() == start + 11
    assert (preds["target"] > preds["origin"]).all()           # every target is in the future
    assert preds["pred_random_forest"].notna().all()
    