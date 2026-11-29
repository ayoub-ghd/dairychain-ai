"""
Stage 3 runner: walk-forward evaluation of all forecasters on SIMULATED data.
Run:  python evaluate_forecasts.py
Writes tables to outputs/ and prints them. Nothing here is real industrial or market performance.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_generation.generator import generate_dataset, load_config
from forecasting.evaluation import (cumulative_metrics, model_columns, summarize,
                                    summarize_by_horizon, surge_stress, walk_forward)
from forecasting.features import planned_cartons


def evaluate(cfg: dict, scenario: str) -> pd.DataFrame:
    daily, _ = generate_dataset(cfg, scenario=scenario)
    req = daily["carton_requirement"].to_numpy()
    plan = planned_cartons(daily["planned_production_l"], cfg)
    dates = pd.DatetimeIndex(daily["date"])
    H = cfg["forecasting"]["horizon_days"]
    preds = walk_forward(cfg, req, plan, dates, cfg["forecasting"]["train_days"], len(daily) - H)
    preds["target_date"] = dates[preds["target"].to_numpy()]
    return preds


def forecast_chart(preds: pd.DataFrame, tag: str) -> go.Figure:
    horizons = (7, 45)
    fig = make_subplots(rows=len(horizons), cols=1, shared_xaxes=True, vertical_spacing=0.1,
                        subplot_titles=[f"Forecast made {h} days ahead vs actual requirement (cartons/day)"
                                        for h in horizons])
    show = {"seasonal_naive": "seasonal naive", "plan_naive": "plan naive", "random_forest": "random forest"}
    cols = model_columns(preds)
    for r, h in enumerate(horizons, start=1):
        sub = preds[preds["h"] == h].sort_values("target")
        fig.add_trace(go.Scatter(x=sub["target_date"], y=sub["actual"], name="actual",
                                 line=dict(color="black", width=1), showlegend=(r == 1)), row=r, col=1)
        for key, label in show.items():
            fig.add_trace(go.Scatter(x=sub["target_date"], y=sub[cols[key]], name=label,
                                     opacity=0.8, showlegend=(r == 1)), row=r, col=1)
    fig.update_layout(height=750, title=f"SIMULATED DATA - walk-forward forecasts, scenario '{tag}'")
    return fig


def main() -> None:
    cfg = load_config()
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    f = cfg["forecasting"]
    window = int(round(cfg["procurement"]["lead_time_mean_days"])) + cfg["policy"]["review_period_days"]
    for tag in ("normal", "scheduled_surge", "unexpected_surge"):
        surge = tag != "normal"
        print(f"\n=================== scenario '{tag}' (SIMULATED DATA) ===================")
        preds = evaluate(cfg, tag)
        if surge:
            start = cfg["scenarios"]["surge_start_day"]
            length = cfg["scenarios"]["surge_duration_days"]

            print("Surge start index:", start)
            print("Surge duration:", length)
            print("Evaluation target range:",
                preds["target"].min(),
                preds["target"].max())

            print("Targets inside surge:",
                ((preds["target"] >= start) &
                (preds["target"] < start + length)).sum())
        daily_tbl = summarize(preds)
        h_tbl = summarize_by_horizon(preds, cfg["production"]["plan_horizon_days"], f["horizon_days"])
        cum_tbl = cumulative_metrics(preds, window)
        print("\nDaily accuracy over all origins and horizons (lower is better):")
        print(daily_tbl.round(2).to_string(index=False))
        print("\nWAPE (%) by forecast horizon (days ahead):")
        print(h_tbl.round(2).to_string(index=False))
        print(f"\nError of the TOTAL demand over the next {window} days (lead time + review):")
        print(cum_tbl.round(2).to_string(index=False))
        daily_tbl.to_csv(out / f"forecast_metrics_{tag}.csv", index=False)
        h_tbl.to_csv(out / f"forecast_by_horizon_{tag}.csv", index=False)
        cum_tbl.to_csv(out / f"forecast_cumulative_{tag}.csv", index=False)
        if surge:
            s = cfg["scenarios"]
            st = surge_stress(preds, s["surge_start_day"], s["surge_duration_days"])
            print("\nStress test: target days INSIDE the demand-surge window:")
            print(st.round(2).to_string(index=False))
            st.to_csv(out / f"forecast_surge_stress_{tag}.csv", index=False)
        forecast_chart(preds, tag).write_html(out / f"forecast_vs_actual_{tag}.html")
        print(f"\nSaved tables and outputs/forecast_vs_actual_{tag}.html")


if __name__ == "__main__":
    main()