"""
Dashboard data layer (no Streamlit import, so it can be tested).
Everything here CALLS the existing project modules; nothing is hardcoded. ALL RESULTS ARE SIMULATED.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from data_generation.generator import SCENARIOS, generate_exogenous
from modules.evaluation import (RetunedHistory, config_fingerprint, forecast_lookup, policy_names,
                                window_kpis)
from modules.procurement import TOBEPolicy
from modules.simulation import HistoryPolicy, SwitchPolicy, simulate

SCENARIO_LABELS = {"normal": "Normal", "scheduled_surge": "Scheduled demand surge",
                   "unexpected_surge": "Unexpected demand surge",
                   "packaging_disruption": "Packaging supplier disruption"}
ARM_LABELS = {"as_is": "AS-IS today (simulated late ordering)",
              "as_is_nolate": "AS-IS without late ordering",
              "to_be": "TO-BE (95% service level)"}
SAVED_FILES = {"arms": "comparison_arms.csv", "paired": "comparison_paired.csv",
               "needed": "comparison_stock_needed.csv", "summary": "comparison_summary.csv",
               "raw": "comparison_raw.csv"}


@dataclass
class Arm:
    key: str
    label: str
    daily: pd.DataFrame
    orders: pd.DataFrame
    kpis: dict


@dataclass
class RunResult:
    scenario: str
    seed: int
    lo: int
    hi: int
    dates: pd.DatetimeIndex
    requirement: np.ndarray
    forecasts: dict
    arms: dict
    recs: dict            # review day -> Recommendation of the TO-BE
    event: tuple | None   # (first day, last day + 1) of the surge / disruption window
    seconds: float


def event_window(cfg: dict, scenario: str):
    sc = cfg["scenarios"]
    if scenario in ("scheduled_surge", "unexpected_surge"):
        return sc["surge_start_day"], sc["surge_start_day"] + sc["surge_duration_days"]
    if scenario == "packaging_disruption":
        return (sc["supplier_disruption_start_day"],
                sc["supplier_disruption_start_day"] + sc["supplier_disruption_duration_days"])
    return None


def run_simulation(cfg: dict, scenario: str, seed: int, progress=None, lookup: dict | None = None) -> RunResult:
    """
    Same pipeline as the saved evaluation (modules.evaluation.run_one) for ONE scenario and seed:
    world -> out-of-sample forecasts -> AS-IS today, AS-IS without late ordering, TO-BE (all from day lo
    with the same stock and open orders).
    """
    say = progress or (lambda msg: None)
    t0 = time.time()
    lo = cfg["forecasting"]["train_days"]
    say("1/4  Generating the simulated world (demand, milk, production, cartons required)")
    exo = generate_exogenous(cfg, scenario, seed)
    hi = exo["n"] - cfg["forecasting"]["horizon_days"]
    if lookup is None:
        say("2/4  Forecasting: walk-forward Random Forest, out-of-sample (the slow step, up to a minute)")
        lookup = forecast_lookup(cfg, exo, lo, hi, cfg["evaluation"]["n_estimators"])
    say("3/4  Simulating AS-IS today and AS-IS without late ordering")
    arms: dict[str, Arm] = {}

    def add(key, daily, orders):
        arms[key] = Arm(key, ARM_LABELS[key], daily, orders, window_kpis(daily, orders, lo, hi, cfg))

    d, o = simulate(exo, cfg, HistoryPolicy(cfg, exo))
    add("as_is", d, o)
    hp = dict(cfg["history_policy"], late_order_probability=0.0)
    d, o = simulate(exo, cfg, RetunedHistory(cfg, exo, hp, lo))
    add("as_is_nolate", d, o)
    say("4/4  Simulating the TO-BE policy (forecast -> safety stock -> reorder point -> recommendation)")
    pol = TOBEPolicy(cfg, lookup)
    d, o = simulate(exo, cfg, SwitchPolicy(HistoryPolicy(cfg, exo), pol, lo))
    add("to_be", d, o)
    window = [r for r in pol.log if lo <= r.day < hi]
    arms["to_be"].kpis["alerts_high"] = sum(r.risk.level == "HIGH" for r in window)
    arms["to_be"].kpis["alerts_critical"] = sum(r.risk.level == "CRITICAL" for r in window)
    return RunResult(scenario, seed, lo, hi, pd.DatetimeIndex(exo["dates"]), np.asarray(exo["requirement"]),
                     lookup, arms, {r.day: r for r in window}, event_window(cfg, scenario),
                     time.time() - t0)


_CACHE: dict = {}


def run_simulation_cached(cfg: dict, scenario: str, seed: int, progress=None) -> RunResult:
    """Process-level cache: the same scenario, seed and configuration is computed once."""
    key = (scenario, int(seed), config_fingerprint(cfg))
    if key in _CACHE:
        if progress:
            progress("Loaded from this session's cache (same scenario, seed and configuration)")
        return _CACHE[key]
    _CACHE[key] = run_simulation(cfg, scenario, int(seed), progress)
    return _CACHE[key]


def default_review_day(cfg: dict, res: RunResult) -> int:
    """Fixed rule: the first review day on or after the event start day (same for every scenario)."""
    start = cfg["scenarios"]["surge_start_day"]
    days = sorted(res.recs)
    return next((d for d in days if d >= start), days[0])


def orders_in_transit(cfg: dict, res: RunResult, day: int) -> pd.DataFrame:
    """Orders of the TO-BE open on `day`, as the BUYER knows them (a delay shows only once announced)."""
    o = res.arms["to_be"].orders
    today = res.dates[day]
    lead = int(round(cfg["procurement"]["lead_time_mean_days"]))
    m = o[(o["order_date"] < today) & (o["arrival_date"] > today)]
    rows = []
    for _, r in m.iterrows():
        seen = pd.notna(r["supplier_delay_visible_from"]) and r["supplier_delay_visible_from"] <= today
        rows.append({"Order date": r["order_date"].date(), "Cartons": int(r["order_quantity"]),
                     "Expected arrival": (r["order_date"] + pd.Timedelta(days=lead)).date(),
                     "Confirmed arrival": r["arrival_date"].date() if seen else None,
                     "Note": "supplier delay announced" if seen else ""})
    cols = ["Order date", "Cartons", "Expected arrival", "Confirmed arrival", "Note"]
    return pd.DataFrame(rows, columns=cols)


def forecast_vs_actual(res: RunResult, day: int, period_days: int) -> dict:
    f = np.asarray(res.forecasts[day], dtype=float)
    a = res.requirement[day + 1: day + 1 + len(f)].astype(float)
    f, a = f[: len(a)], a
    p = min(period_days, len(a))
    return {"dates": res.dates[day + 1: day + 1 + len(a)], "forecast": f, "actual": a,
            "wape_pct": 100 * float(np.abs(f[:p] - a[:p]).sum() / a[:p].sum()),
            "bias_pct": 100 * float((f[:p].sum() - a[:p].sum()) / a[:p].sum()), "period": p}


def arm_comparison(res: RunResult) -> pd.DataFrame:
    rows = []
    for key in ("as_is", "as_is_nolate", "to_be"):
        k = res.arms[key].kpis
        rows.append({"Policy": ARM_LABELS[key], "Stock-out days": k["stockout_days"],
                     "Average stock (cartons)": round(k["avg_stock"]), "Fill rate (%)": k["fill_rate_%"],
                     "Days below 20 days of cover": k["days_below_cover"], "Orders placed": k["orders"],
                     "Unmet cartons": int(k["unmet_cartons"])})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- saved 20-seed evaluation
def load_saved(outputs_dir: Path) -> tuple[dict, list]:
    data, missing = {}, []
    for key, name in SAVED_FILES.items():
        p = Path(outputs_dir) / name
        if p.exists():
            data[key] = pd.read_csv(p)
        else:
            missing.append(name)
    return data, missing


def short_labels(cfg: dict) -> dict:
    n = policy_names(cfg)
    return {n["asis_current"]: "AS-IS today", n["asis_nolate_current"]: "AS-IS no late ordering",
            n["control"]: "AS-IS + requirement signal", n["tobe_headline"]: "TO-BE",
            n["tobe_naive"]: "TO-BE naive forecast", n["tobe_blind"]: "TO-BE not told supplier delays",
            n["tobe_approval"]: "TO-BE with approval delays"}


def arms_for_display(arms: pd.DataFrame, scenario: str, labels: dict) -> pd.DataFrame:
    g = arms[arms["scenario"] == scenario].copy()
    g["Policy"] = g["policy"].map(labels)
    g["avg_stock"] = g["avg_stock"].round(0)
    return g.rename(columns={"stockout_days": "Stock-out days", "avg_stock": "Average stock (cartons)",
                             "fill_rate_%": "Fill rate (%)", "days_below_cover": "Days below 20 days of cover",
                             "orders": "Orders"})[["Policy", "Stock-out days", "Average stock (cartons)",
                                                   "Fill rate (%)", "Days below 20 days of cover", "Orders"]]


def paired_for_display(paired: pd.DataFrame, scenario: str, labels: dict) -> pd.DataFrame:
    g = paired[paired["scenario"] == scenario]
    out = pd.DataFrame({
        "Comparison": g["arm"].map(labels) + "  vs  " + g["baseline"].map(labels),
        "Δ stock-out days (mean ± 95% CI)": [f"{m:+.1f} ± {h:.1f}" for m, h in
                                                    zip(g["mean_diff_stockout_days"], g["ci95_halfwidth"])],
        "First policy better / tie / worse": [f"{b} / {t} / {w}" for b, t, w in
                                                      zip(g["arm_better_in_seeds"], g["ties"], g["arm_worse_in_seeds"])],
        "Sign-test p (descriptive)": ["n/a (all ties)" if pd.isna(p) else f"{p:.3g}" for p in g["sign_test_p"]],
        "Δ average stock (cartons)": g["mean_diff_avg_stock"].round(0).astype(int).to_numpy()})
    return out.reset_index(drop=True)


def needed_for_display(needed: pd.DataFrame, scenario: str) -> pd.DataFrame:
    g = needed[(needed["scenario"] == scenario) & needed["comparison"].str.contains("paired")]
    names = {"to_be minus as_is (paired)": "TO-BE minus AS-IS today",
             "to_be minus as_is_nolate (paired)": "TO-BE minus AS-IS without late ordering"}
    return pd.DataFrame({"Comparison": g["comparison"].map(names).to_numpy(),
                         "Seeds reaching target": g["seeds_reaching_target"].to_numpy(),
                         "Δ stock needed (cartons)": g["mean_stock_needed"].round(0).astype(int).to_numpy()})