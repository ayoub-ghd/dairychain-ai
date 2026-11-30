"""
AS-IS vs TO-BE comparison. ALL RESULTS ARE SIMULATED and describe a synthetic world, not a real plant.

Fair-comparison design
  * the WORLD (requirement, lead-time draws, supplier disruption) is the same for every policy;
  * every policy shares the same history until the evaluation year starts (`start` = train_days), then
    each one takes over with the same stock and the same open orders;
  * the TO-BE uses only OUT-OF-SAMPLE forecasts (walk-forward, retrained every 60 days);
  * dense sweeps of BOTH policies, so they are compared at equal stock without interpolation;
  * controls that separate the sources of the TO-BE advantage:
        as_is_nolate      today's buyer WITHOUT the simulated late ordering
        control           today's buyer reading the same uncensored requirement as the TO-BE
        to_be_naive       TO-BE with a seasonal-naive forecast instead of the Random Forest
        to_be_blind       TO-BE that is NOT told about supplier delays
        to_be_approval    TO-BE whose orders suffer the same simulated lateness as the AS-IS buyer
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from data_generation.generator import generate_exogenous
from forecasting.baselines import seasonal_naive_forecast
from forecasting.evaluation import walk_forward
from forecasting.features import planned_cartons
from modules.procurement import TOBEPolicy
from modules.simulation import HistoryPolicy, SwitchPolicy, simulate


# ------------------------------------------------------------------ policies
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


class ApprovalDelay:
    """
    Wraps a policy so that its orders are late with the SAME simulated luck as the AS-IS buyer
    (probability and delay from history_policy, same random numbers). Removes the asymmetry
    'only the AS-IS buyer orders late'.
    """

    def __init__(self, inner, cfg: dict, exo: dict):
        self.inner = inner
        self.p = cfg["history_policy"]["late_order_probability"]
        self.late_u, self.late_len = exo["late_u"], exo["late_len"]
        self.hold_until = None

    def decide(self, t, s):
        decision = self.inner.decide(t, s)
        if decision is None:
            self.hold_until = None
            return None
        if self.hold_until is None and self.late_u[t] < self.p:
            self.hold_until = t + int(self.late_len[t])
            return None
        if self.hold_until is not None and t < self.hold_until:
            return None
        self.hold_until = None
        return decision


# ------------------------------------------------------------------ forecasts
def forecast_lookup(cfg: dict, exo: dict, start: int, end: int, n_estimators: int) -> dict[int, np.ndarray]:
    """Out-of-sample forecasts (next 60 days) for every review day in [start, end): origin -> array."""
    plan_c = planned_cartons(exo["plan"], cfg)
    preds = walk_forward(cfg, exo["requirement"], plan_c, pd.DatetimeIndex(exo["dates"]),
                         start, end, n_estimators, ablation=False)
    review = cfg["policy"]["review_period_days"]
    sub = preds[preds["origin"] % review == 0]
    return {int(o): g.sort_values("h")["pred_random_forest"].to_numpy() for o, g in sub.groupby("origin")}


def naive_lookup(cfg: dict, exo: dict, start: int, end: int) -> dict[int, np.ndarray]:
    """Same lookup built from the seasonal-naive baseline (no machine learning): ablation of the forecaster."""
    review, H = cfg["policy"]["review_period_days"], cfg["forecasting"]["horizon_days"]
    return {t: np.asarray(seasonal_naive_forecast(exo["requirement"], t, H), dtype=float)
            for t in range(start, end) if t % review == 0}


# ------------------------------------------------------------------ KPIs
def days_below_cover(daily: pd.DataFrame, lo: int, hi: int, cover_days: int) -> int:
    """Days of the window on which the stock covers fewer than `cover_days` days of average demand."""
    w = daily.iloc[lo:hi]
    target = cover_days * float(w["carton_requirement"].mean())
    return int((w["stock_end_of_day"] < target).sum())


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
        # PROXY: cartons that could not be filled are production that could not be packed
        "lost_production_l": unmet / (1 + waste) * vol,
        "avg_stock": float(w["stock_end_of_day"].mean()),
        "min_stock": int(w["stock_end_of_day"].min()),
        "days_below_cover": days_below_cover(daily, lo, hi, cfg["evaluation"]["low_stock_cover_days"]),
        "orders": len(ow),
        "cartons_ordered": int(ow["order_quantity"].sum()),
        "affected_supplier_orders": len(hit),
        "added_supplier_delay_days": float(hit["supplier_delay_days"].mean()) if len(hit) else 0.0,
    }


# ------------------------------------------------------------------ the experiment
def _fmt(x: float) -> str:
    return f"{x:g}"


def policy_names(cfg: dict) -> dict:
    ev, hp, pol = cfg["evaluation"], cfg["history_policy"], cfg["policy"]
    sw = ev["asis_sweep"]
    rds = sorted(set(range(sw["start"], sw["stop"] + 1, sw["step"])) | {hp["reorder_point_days_cover"]})
    sls = sorted(set(ev["tobe_sweep_service_levels"]) | {pol["service_level"]})
    cur, head = hp["reorder_point_days_cover"], f"to_be_{_fmt(100 * pol['service_level'])}"
    return {"asis_current": f"as_is_{cur}", "asis_nolate_current": f"as_is_nolate_{cur}",
            "control": f"control_as_is_requirement_{cur}", "tobe_headline": head,
            "tobe_blind": f"{head}_blind", "tobe_naive": f"{head}_naive_forecast",
            "tobe_approval": f"{head}_approval_delay",
            "reorder_days": rds, "service_levels": sls}


def run_one(cfg: dict, scenario: str, seed: int, lookup: dict | None = None,
            naive: dict | None = None) -> list[dict]:
    """All policies, one scenario, one seed. Forecast lookups can be injected (tests)."""
    lo = cfg["forecasting"]["train_days"]
    exo = generate_exogenous(cfg, scenario, seed)
    hi = exo["n"] - cfg["forecasting"]["horizon_days"]
    if lookup is None:
        lookup = forecast_lookup(cfg, exo, lo, hi, cfg["evaluation"]["n_estimators"])
    if naive is None:
        naive = naive_lookup(cfg, exo, lo, hi)
    names = policy_names(cfg)
    rows = []

    def add(name: str, kind: str, daily, orders, alerts=(np.nan, np.nan)):
        k = window_kpis(daily, orders, lo, hi, cfg)
        k.update(seed=seed, scenario=scenario, policy=name, kind=kind,
                 alerts_high=alerts[0], alerts_critical=alerts[1])
        rows.append(k)

    def tobe_run(name, kind, c, fc, wrap=False):
        pol = TOBEPolicy(c, fc)
        second = ApprovalDelay(pol, c, exo) if wrap else pol
        d, o = simulate(exo, c, SwitchPolicy(HistoryPolicy(cfg, exo), second, lo))
        window = [r for r in pol.log if lo <= r.day < hi]
        add(name, kind, d, o, (sum(r.risk.level == "HIGH" for r in window),
                               sum(r.risk.level == "CRITICAL" for r in window)))

    base_hp = cfg["history_policy"]
    batch = base_hp["order_up_to_days_cover"] - base_hp["reorder_point_days_cover"]
    for rd in names["reorder_days"]:
        for kind, late in (("as_is", base_hp["late_order_probability"]), ("as_is_nolate", 0.0)):
            hp = dict(base_hp, reorder_point_days_cover=rd, order_up_to_days_cover=rd + batch,
                      late_order_probability=late)
            d, o = simulate(exo, cfg, RetunedHistory(cfg, exo, hp, lo))
            add(f"{kind}_{rd}", kind, d, o)
    d, o = simulate(exo, cfg, RequirementSignalHistory(cfg, exo, dict(base_hp), lo))
    add(names["control"], "control", d, o)
    for sl in names["service_levels"]:
        c = copy.deepcopy(cfg)
        c["policy"]["service_level"] = sl
        tobe_run(f"to_be_{_fmt(100 * sl)}", "to_be", c, lookup)
    tobe_run(names["tobe_naive"], "variant", cfg, naive)
    tobe_run(names["tobe_approval"], "variant", cfg, lookup, wrap=True)
    blind = copy.deepcopy(cfg)
    blind["policy"]["use_supplier_delay_info"] = False
    tobe_run(names["tobe_blind"], "variant", blind, lookup)
    return rows


def config_fingerprint(cfg: dict) -> str:
    """Hash of everything that influences results (the seed range and number of seeds do not)."""
    c = copy.deepcopy(cfg)
    ev = dict(c["evaluation"])
    ev.pop("n_replications", None)
    ev.pop("first_seed", None)
    c["evaluation"] = ev
    return hashlib.sha256(json.dumps(c, sort_keys=True, default=str).encode()).hexdigest()[:12]


def run_all(cfg: dict, n_seeds: int, raw_csv: Path, scenarios, first_seed: int | None = None,
            progress=print) -> pd.DataFrame:
    """
    Run all (seed, scenario) pairs; every finished pair is saved to `raw_csv`, so an interrupted run
    resumes. Refuses to mix results produced with a different configuration.
    """
    fp = config_fingerprint(cfg)
    first = cfg["evaluation"]["first_seed"] if first_seed is None else first_seed
    rows: list[dict] = []
    if raw_csv.exists():
        done = pd.read_csv(raw_csv)
        if "config_hash" not in done.columns or set(done["config_hash"]) != {fp}:
            raise ValueError(f"{raw_csv} was produced with a different configuration or code version; "
                             "run again with --fresh")
        rows = done.to_dict("records")
    finished = {(int(r["seed"]), r["scenario"]) for r in rows}
    for seed in range(first, first + n_seeds):
        for sc in scenarios:
            if (seed, sc) in finished:
                continue
            progress(f"seed {seed}  scenario {sc} ...")
            new = run_one(cfg, sc, seed)
            for r in new:
                r["config_hash"] = fp
            rows += new
            pd.DataFrame(rows).to_csv(raw_csv, index=False)
    raw = pd.DataFrame(rows)
    return raw[raw["seed"].between(first, first + n_seeds - 1)]


# ------------------------------------------------------------------ tables
KPI_COLUMNS = ["stockout_days", "unmet_cartons", "fill_rate_%", "lost_production_l", "avg_stock",
               "days_below_cover", "orders", "affected_supplier_orders", "alerts_high", "alerts_critical"]


def summarize(raw: pd.DataFrame) -> pd.DataFrame:
    """Mean over seeds of every KPI, per scenario and policy (kind kept for the charts)."""
    g = raw.groupby(["scenario", "policy", "kind"], sort=False)[KPI_COLUMNS + ["min_stock"]].mean()
    return g.reset_index()


def paired(raw: pd.DataFrame, scenario: str, arm: str, baseline: str) -> dict:
    """Seed-by-seed comparison of the stock-out days of `arm` against `baseline` (negative = arm better)."""
    from scipy import stats
    g = raw[raw["scenario"] == scenario]
    a = g[g["policy"] == arm].set_index("seed")
    b = g[g["policy"] == baseline].set_index("seed")
    diff = (a["stockout_days"] - b["stockout_days"]).to_numpy(float)
    n = len(diff)
    better, worse = int((diff < 0).sum()), int((diff > 0).sum())
    half = float(stats.t.ppf(0.975, n - 1) * diff.std(ddof=1) / np.sqrt(n)) if n > 1 else float("nan")
    p = float(stats.binomtest(better, better + worse, 0.5).pvalue) if better + worse else float("nan")
    return {"scenario": scenario, "arm": arm, "baseline": baseline, "seeds": n,
            "mean_diff_stockout_days": float(diff.mean()), "ci95_halfwidth": half,
            "arm_better_in_seeds": better, "ties": int((diff == 0).sum()), "arm_worse_in_seeds": worse,
            "sign_test_p": p,
            "mean_diff_avg_stock": float((a["avg_stock"] - b["avg_stock"]).mean())}


def paired_table(raw: pd.DataFrame, names: dict, scenarios) -> pd.DataFrame:
    pairs = [(names["tobe_headline"], names["asis_current"]),
             (names["tobe_headline"], names["asis_nolate_current"]),
             (names["tobe_approval"], names["asis_current"]),
             (names["tobe_naive"], names["tobe_headline"]),
             (names["tobe_blind"], names["tobe_headline"]),
             (names["control"], names["asis_current"])]
    return pd.DataFrame([paired(raw, sc, a, b) for sc in scenarios for a, b in pairs])


def arms_table(raw: pd.DataFrame, names: dict) -> pd.DataFrame:
    keep = [names[k] for k in ("asis_current", "asis_nolate_current", "control", "tobe_headline",
                               "tobe_naive", "tobe_blind", "tobe_approval")]
    s = summarize(raw)
    s = s[s["policy"].isin(keep)].copy()
    s["policy"] = pd.Categorical(s["policy"], categories=keep, ordered=True)
    return s.sort_values(["scenario", "policy"], kind="stable").reset_index(drop=True)


def stock_needed(raw: pd.DataFrame, target: int, scenarios) -> pd.DataFrame:
    """
    For each seed and policy family: the smallest average stock among its sweep settings that reaches at
    most `target` stock-out days. Needs no interpolation. (AS-IS families have more settings to pick
    from, which favours them: conservative for the TO-BE.)
    """
    rows = []
    for sc in scenarios:
        need = {}
        for kind in ("as_is", "as_is_nolate", "to_be"):
            g = raw[(raw["scenario"] == sc) & (raw["kind"] == kind) & (raw["stockout_days"] <= target)]
            need[kind] = g.groupby("seed")["avg_stock"].min()
            rows.append({"scenario": sc, "comparison": kind, "seeds_reaching_target": len(need[kind]),
                         "mean_stock_needed": float(need[kind].mean()) if len(need[kind]) else np.nan})
        for other in ("as_is", "as_is_nolate"):
            common = need["to_be"].index.intersection(need[other].index)
            rows.append({"scenario": sc, "comparison": f"to_be minus {other} (paired)",
                         "seeds_reaching_target": len(common),
                         "mean_stock_needed": float((need["to_be"][common] - need[other][common]).mean())
                         if len(common) else np.nan})
    return pd.DataFrame(rows)