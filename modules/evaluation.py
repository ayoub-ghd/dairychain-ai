"""
AS-IS vs TO-BE comparison. ALL RESULTS ARE SIMULATED and describe a synthetic world, not a real plant.

Fair-comparison design
  * the WORLD (requirement, lead-time draws, supplier disruption) is the same for every policy;
  * every policy shares the same history until the evaluation year starts (`start` = train_days), then
    each one takes over with the same stock and the same open orders;
  * the TO-BE uses only OUT-OF-SAMPLE forecasts (walk-forward, retrained every 60 days);
  * controls: AS-IS buyers re-tuned to hold more stock, and an AS-IS buyer that reads the same
    uncensored requirement as the TO-BE (separates 'more stock' and 'better information' from
    'better method').
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd

from data_generation.generator import generate_exogenous
from forecasting.evaluation import walk_forward
from forecasting.features import planned_cartons
from modules.procurement import TOBEPolicy
from modules.simulation import HistoryPolicy, SwitchPolicy, simulate


class RetunedHistory(HistoryPolicy):
    """The same AS-IS buyer (same late-ordering luck), but with other parameters from day `switch` on."""

    def __init__(self, cfg: dict, exo: dict, new_hp: dict, switch: int):
        super().__init__(cfg, exo)
        self.new_hp, self.switch = new_hp, switch

    def decide(self, t, s):
        if t >= self.switch:
            self.hp = self.new_hp
        return super().decide(t, s)


class RequirementSignalHistory(RetunedHistory):
    """
    CONTROL: today's AS-IS rule unchanged, except that from day `switch` it estimates demand from the
    cartons REQUIRED (what production needed, even when stock-out blocked it) instead of the cartons
    actually consumed. The TO-BE also reads the requirement, so this separates 'better information'
    from 'better method'.
    """

    def decide(self, t, s):
        if t >= self.switch:
            s = copy.copy(s)
            s.consumed_history = s.requirement_history
        return super().decide(t, s)


def forecast_lookup(cfg: dict, exo: dict, start: int, end: int, n_estimators: int) -> dict[int, np.ndarray]:
    """Out-of-sample forecasts (next 60 days) for every review day in [start, end): origin -> array."""
    plan_c = planned_cartons(exo["plan"], cfg)
    preds = walk_forward(cfg, exo["requirement"], plan_c, pd.DatetimeIndex(exo["dates"]),
                         start, end, n_estimators, ablation=False)
    review = cfg["policy"]["review_period_days"]
    sub = preds[preds["origin"] % review == 0]
    return {int(o): g.sort_values("h")["pred_random_forest"].to_numpy() for o, g in sub.groupby("origin")}


def recovery_days(daily: pd.DataFrame, lo: int, hi: int, cover_days: int) -> float:
    """
    Days from the end of the LAST stock-out of the window until the stock covers `cover_days` days of
    demand again (NaN if there was no stock-out; if it never recovers, the days left in the window).
    """
    w = daily.iloc[lo:hi]
    out = np.nonzero(w["unmet_demand"].to_numpy() > 0)[0]
    if len(out) == 0:
        return float("nan")
    last = int(out[-1])
    target = cover_days * float(w["carton_requirement"].mean())
    ok = np.nonzero(w["stock_end_of_day"].to_numpy()[last + 1:] >= target)[0]
    return float(ok[0] + 1) if len(ok) else float(len(w) - last - 1)


def window_kpis(daily: pd.DataFrame, orders: pd.DataFrame, lo: int, hi: int, cfg: dict) -> dict:
    w = daily.iloc[lo:hi]
    vol, waste = cfg["product"]["carton_volume_l"], cfg["product"]["waste_rate"]
    ow = orders[(orders["order_date"] >= daily["date"].iloc[lo]) & (orders["order_date"] < daily["date"].iloc[hi])]
    hit = ow[ow["supplier_disrupted"]]
    unmet = float(w["unmet_demand"].sum())
    return {
        "stockout_days": int((w["unmet_demand"] > 0).sum()),
        "unmet_cartons": int(unmet),
        "fill_rate_%": 100 * (1 - unmet / float(w["carton_requirement"].sum())),
        "lost_production_l": unmet / (1 + waste) * vol,
        "avg_stock": float(w["stock_end_of_day"].mean()),
        "min_stock": int(w["stock_end_of_day"].min()),
        "orders": len(ow),
        "cartons_ordered": int(ow["order_quantity"].sum()),
        "affected_supplier_orders": len(hit),
        "added_supplier_delay_days": float(hit["supplier_delay_days"].mean()) if len(hit) else 0.0,
        "recovery_days": recovery_days(daily, lo, hi, cfg["evaluation"]["recovery_cover_days"]),
    }


def policy_names(cfg: dict) -> dict:
    ev, hp, pol = cfg["evaluation"], cfg["history_policy"], cfg["policy"]
    rds = sorted(set(ev["asis_sweep_reorder_days"]) | {hp["reorder_point_days_cover"]})
    sls = sorted(set(ev["tobe_sweep_service_levels"]) | {pol["service_level"]})
    return {"asis_current": f"as_is_{hp['reorder_point_days_cover']}",
            "tobe_headline": f"to_be_{round(100 * pol['service_level'])}",
            "control": f"control_as_is_requirement_{hp['reorder_point_days_cover']}",
            "reorder_days": rds, "service_levels": sls}


def run_one(cfg: dict, scenario: str, seed: int, lookup: dict | None = None) -> list[dict]:
    """All policies, one scenario, one seed. `lookup` can be injected (tests); otherwise it is computed."""
    lo = cfg["forecasting"]["train_days"]
    exo = generate_exogenous(cfg, scenario, seed)
    hi = exo["n"] - cfg["forecasting"]["horizon_days"]
    if lookup is None:
        lookup = forecast_lookup(cfg, exo, lo, hi, cfg["evaluation"]["n_estimators"])
    names = policy_names(cfg)
    rows = []

    def add(name: str, kind: str, daily, orders, alerts=(np.nan, np.nan)):
        k = window_kpis(daily, orders, lo, hi, cfg)
        k.update(seed=seed, scenario=scenario, policy=name, kind=kind,
                 alerts_high=alerts[0], alerts_critical=alerts[1])
        rows.append(k)

    base_hp = cfg["history_policy"]
    batch = base_hp["order_up_to_days_cover"] - base_hp["reorder_point_days_cover"]
    for rd in names["reorder_days"]:
        hp = dict(base_hp, reorder_point_days_cover=rd, order_up_to_days_cover=rd + batch)
        d, o = simulate(exo, cfg, RetunedHistory(cfg, exo, hp, lo))
        add(f"as_is_{rd}", "as_is", d, o)
    d, o = simulate(exo, cfg, RequirementSignalHistory(cfg, exo, dict(base_hp), lo))
    add(names["control"], "control", d, o)
    for sl in names["service_levels"]:
        c = copy.deepcopy(cfg)
        c["policy"]["service_level"] = sl
        pol = TOBEPolicy(c, lookup)
        d, o = simulate(exo, c, SwitchPolicy(HistoryPolicy(cfg, exo), pol, lo))
        window = [r for r in pol.log if lo <= r.day < hi]
        add(f"to_be_{round(100 * sl)}", "to_be", d, o,
            (sum(r.risk.level == "HIGH" for r in window), sum(r.risk.level == "CRITICAL" for r in window)))
    return rows


def run_all(cfg: dict, n_seeds: int, raw_csv: Path, scenarios, progress=print) -> pd.DataFrame:
    """Run all (seed, scenario) pairs; results are appended to `raw_csv`, so an interrupted run resumes."""
    done = pd.read_csv(raw_csv) if raw_csv.exists() else pd.DataFrame()
    rows = done.to_dict("records") if len(done) else []
    finished = {(r["seed"], r["scenario"]) for r in rows}
    base = cfg["project"]["random_seed"]
    for seed in range(base, base + n_seeds):
        for sc in scenarios:
            if (seed, sc) in finished:
                continue
            progress(f"seed {seed}  scenario {sc} ...")
            rows += run_one(cfg, sc, seed)
            pd.DataFrame(rows).to_csv(raw_csv, index=False)
    raw = pd.DataFrame(rows)
    return raw[raw["seed"].between(base, base + n_seeds - 1)]


KPI_COLUMNS = ["stockout_days", "unmet_cartons", "fill_rate_%", "lost_production_l", "avg_stock",
               "orders", "recovery_days", "affected_supplier_orders", "alerts_high", "alerts_critical"]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds of every KPI, per scenario and policy."""
    return (raw.groupby(["scenario", "policy"], sort=False)[KPI_COLUMNS + ["min_stock"]]
            .mean().reset_index())


def matched_stock_stockouts(asis_stock, asis_stockouts, target_stock: float) -> float:
    """Stock-out days a re-tuned AS-IS buyer would have at the SAME average stock (linear interpolation)."""
    x, y = np.asarray(asis_stock, dtype=float), np.asarray(asis_stockouts, dtype=float)
    order = np.argsort(x)
    return float(np.interp(target_stock, x[order], y[order]))


def headline(raw: pd.DataFrame, names: dict) -> pd.DataFrame:
    """TO-BE vs the current AS-IS buyer, and vs a re-tuned AS-IS at the same average stock (paired by seed)."""
    from scipy import stats
    out = []
    for sc, g in raw.groupby("scenario", sort=False):
        a = g[g["policy"] == names["asis_current"]].set_index("seed")
        t = g[g["policy"] == names["tobe_headline"]].set_index("seed")
        c = g[g["policy"] == names["control"]].set_index("seed")
        sweep = g[g["kind"] == "as_is"]
        matched = np.array([matched_stock_stockouts(
            sweep[sweep["seed"] == s]["avg_stock"], sweep[sweep["seed"] == s]["stockout_days"],
            t.loc[s, "avg_stock"]) for s in t.index])
        diff = (t["stockout_days"] - a["stockout_days"]).to_numpy(float)
        n = len(diff)
        half = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
        out.append({
            "scenario": sc, "seeds": n,
            "as_is_stockout_days": a["stockout_days"].mean(), "to_be_stockout_days": t["stockout_days"].mean(),
            "diff_stockout_days": diff.mean(), "diff_95%_CI_halfwidth": half,
            "to_be_better_in_seeds": int((diff < 0).sum()),
            "control_as_is_requirement_signal_stockout_days": c["stockout_days"].mean(),
            "as_is_unmet_cartons": a["unmet_cartons"].mean(), "to_be_unmet_cartons": t["unmet_cartons"].mean(),
            "as_is_fill_%": a["fill_rate_%"].mean(), "to_be_fill_%": t["fill_rate_%"].mean(),
            "stock_change_%": 100 * float((t["avg_stock"] / a["avg_stock"] - 1).mean()),
            "retuned_as_is_same_stock_stockout_days": matched.mean(),
            "to_be_better_than_retuned_in_seeds": int((t["stockout_days"].to_numpy() < matched).sum()),
        })
    return pd.DataFrame(out)