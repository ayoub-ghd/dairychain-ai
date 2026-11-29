
import numpy as np


def moving_average_forecast(req, origin, horizon, window=28):
    """
    Predict future demand using the average of the last 28 days.
    """
    history = np.asarray(req, dtype=float)[:origin + 1]

    if len(history) < window:
        raise ValueError("Not enough history for moving average")

    average = np.mean(history[-window:])

    return np.full(horizon, average)


def seasonal_naive_forecast(req, origin, horizon, weeks=4):
    """
    Predict each future day using the average of the last
    four observations of the same weekday.
    """
    history = np.asarray(req, dtype=float)
    predictions = []

    for h in range(1, horizon + 1):
        target = origin + h
        k0 = (h + 6) // 7

        indices = [
            target - 7 * (k0 + j)
            for j in range(weeks)
        ]

        if min(indices) < 0:
            raise ValueError("Not enough history for seasonal naive")

        predictions.append(np.mean(history[indices]))

    return np.array(predictions)

def plan_naive_forecast(req, plan_c, origin, horizon, plan_horizon=28):
    """
    Use the known production plan when available.
    Beyond the known plan, fall back to seasonal naive.
    """
    plan_c = np.asarray(plan_c, dtype=float)

    seasonal = seasonal_naive_forecast(
        req, origin, horizon
    )

    predictions = seasonal.copy()

    for h in range(1, horizon + 1):
        if h <= plan_horizon:
            predictions[h - 1] = plan_c[origin + h]

    return predictions
