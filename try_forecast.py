import numpy as np, pandas as pd
from data_generation.generator import generate_dataset, load_config
from forecasting.features import planned_cartons, make_calendar
from forecasting.model import DemandForecaster
from forecasting.baselines import moving_average_forecast, seasonal_naive_forecast

cfg = load_config()
daily, _ = generate_dataset(cfg)
req = daily["carton_requirement"].to_numpy()
plan = planned_cartons(daily["planned_production_l"], cfg)
dates = pd.DatetimeIndex(daily["date"])
cal = make_calendar(dates, cfg)

origin = cfg["forecasting"]["train_days"] + 4
model = DemandForecaster(cfg).fit(req, plan, dates, known_until=origin, cal=cal)
fc = model.forecast(req[: origin + 1], plan, dates, origin)
H = len(fc)
actual = req[origin + 1: origin + 1 + H]
ma = moving_average_forecast(req, origin, H)
sn = seasonal_naive_forecast(req, origin, H)

print("origin date            :", dates[origin].date())
print("forecast length (days) :", H)
for name, f in (("moving average", ma), ("seasonal naive", sn), ("random forest ", fc)):
    print(f"MAE {name}: {np.mean(np.abs(actual - f)):8.0f}")
print("52-day total, actual   :", int(actual[:52].sum()))
print("52-day total, forest   :", int(fc[:52].sum()))
print("first 7 days actual    :", actual[:7].astype(int))
print("first 7 days forest    :", fc[:7].astype(int))