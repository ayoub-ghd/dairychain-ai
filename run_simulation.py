"""
AS-IS vs TO-BE comparison on SIMULATED data.  Run:  python run_simulation.py
Writes outputs/asis_vs_tobe.csv and outputs/value_of_forecast.csv (every row labelled synthetic).
"""
from __future__ import annotations

from pathlib import Path

from data_generation.generator import generate_dataset, load_config
from modules.simulation import (compare_forecasters, compare_policies, moving_average_forecaster,
                                perfect_forecaster, seasonal_naive_forecaster)


def main() -> None:
    cfg = load_config()
    scenarios = {}
    for tag, surge in (("normal", False), ("surge", True)):
        daily, _ = generate_dataset(cfg, surge=surge)
        scenarios[tag] = daily["carton_requirement"].to_numpy()

    table = compare_policies(scenarios, cfg, seeds=range(20))
    Path("outputs").mkdir(exist_ok=True)
    table.to_csv("outputs/asis_vs_tobe.csv", index=False)

    print("\nAS-IS vs TO-BE (SIMULATED data, mean over 20 random lead-time/delay draws)\n")
    cols = ["scenario", "policy", "stockout_days", "unmet_cartons", "service_level_pct",
            "min_stock", "orders", "urgent_orders"]
    print(table[cols].to_string(index=False))
    print("\nSaved outputs/asis_vs_tobe.csv")

    # Step 6: how much does forecast quality matter? (TO-BE only)
    forecasters = {
        "moving average (weak)": moving_average_forecaster,
        "seasonal naive": seasonal_naive_forecaster,
        "perfect forecast (benchmark, not achievable)": perfect_forecaster,
        # Add Ayoub's Random Forest here on Monday: "random forest": <his function>
    }
    vf = compare_forecasters(scenarios, cfg, forecasters, seeds=range(20))
    vf.to_csv("outputs/value_of_forecast.csv", index=False)
    print("\nValue of the forecast (TO-BE, SIMULATED data)\n")
    print(vf[["scenario", "forecaster", "stockout_days", "unmet_cartons", "service_level_pct",
              "min_stock", "avg_stock", "orders"]].to_string(index=False))
    print("\nSaved outputs/value_of_forecast.csv")


if __name__ == "__main__":
    main()