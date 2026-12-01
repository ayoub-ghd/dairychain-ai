"""
DairyChain AI dashboard.  Run from the project folder:   python -m streamlit run dashboard/app.py
ALL DATA AND RESULTS SHOWN ARE SIMULATED. The system recommends; a human approves.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st

from compare_policies import frontier_chart
from data_generation.generator import SCENARIOS, load_config
from dashboard import service, ui
from modules.evaluation import policy_names

st.set_page_config(page_title="DairyChain AI", layout="wide", initial_sidebar_state="expanded")
ui.inject_css()


@st.cache_resource
def get_cfg() -> dict:
    return load_config(str(ROOT / "config.yaml"))


cfg = get_cfg()
ui.header()

# ------------------------------------------------------------------ sidebar: controls
with st.sidebar:
    st.markdown("### Simulation")
    scenario = st.selectbox("Scenario", SCENARIOS, index=SCENARIOS.index("packaging_disruption"),
                            format_func=lambda s: service.SCENARIO_LABELS[s])
    seed = st.number_input("Random seed", min_value=0, max_value=999_999, value=42, step=1)
    run_clicked = st.button("Run simulation", type="primary", width="stretch")
    if 1000 <= seed <= 1019:
        ui.note("This seed belongs to the saved 20-seed evaluation (1000-1019).")
    elif seed == 42:
        ui.note("Seed 42 was used while designing the system: an illustration, not evidence.")
    st.markdown("---")

status_area = st.container()
if run_clicked:
    with status_area:
        with st.status("Running simulation ...", expanded=True) as status:
            res = service.run_simulation_cached(cfg, scenario, int(seed), progress=st.write)
            status.update(label=f"Simulation finished in {res.seconds:.0f} s "
                                f"({service.SCENARIO_LABELS[scenario]}, seed {int(seed)})",
                          state="complete", expanded=False)
    st.session_state["res"] = res
res = st.session_state.get("res")

with st.sidebar:
    day = None
    if res is not None:
        days = sorted(res.recs)
        key = f"day_{res.scenario}_{res.seed}"
        if key not in st.session_state:
            st.session_state[key] = service.default_review_day(cfg, res)
        day = st.select_slider("Review day (weekly)", options=days, key=key)
        st.caption(f"{res.dates[day]:%A %d %B %Y}  ·  day {day}")
        ui.note(f"Showing: {service.SCENARIO_LABELS[res.scenario]}, seed {res.seed}.")
    else:
        ui.note("Choose a scenario and seed, then click Run simulation. Defaults: packaging disruption, seed 42.")

tab_rec, tab_fc, tab_cmp, tab_saved, tab_assume = st.tabs(
    ["Recommendation", "Forecast and inventory", "AS-IS vs TO-BE (this run)",
     "Saved evaluation (20 seeds)", "Assumptions and limits"])

EMPTY = "No simulation has been run yet. Use the sidebar: pick a scenario and a seed, then click **Run simulation**."

# ------------------------------------------------------------------ 1. recommendation
with tab_rec:
    if res is None:
        st.info(EMPTY)
    else:
        rec = res.recs[day]
        ui.banner(f"<b>SIMULATED</b> recommendation for {res.dates[day]:%d %b %Y} "
                  f"({service.SCENARIO_LABELS[res.scenario]}, seed {res.seed}). "
                  "The system recommends; a human approves.")
        pos_note = f"reorder point {ui.fmt(rec.reorder_point)}"
        ui.kpi_row([
            ("Recommended order (cartons)", ui.fmt(rec.order_quantity) if rec.order_quantity else "No order",
             f"order up to {ui.fmt(rec.order_up_to)}" if rec.order_quantity else "position above reorder point"),
            ("Risk level", rec.risk.level,
             f"stock-out in {rec.risk.first_stockout_day} days if nothing new arrives"
             if rec.risk.first_stockout_day is not None else "no stock-out projected in the horizon",
             ui.RISK_COLORS[rec.risk.level]),
            ("Coverage (days)", ui.fmt(rec.days_of_cover), "of forecast demand in stock"),
            ("Stock on hand", ui.fmt(rec.stock), "cartons"),
            ("Inventory position", ui.fmt(rec.position), pos_note),
            ("Safety stock", ui.fmt(rec.safety_stock), f"forecast error used {rec.sigma_rel:.1%}"),
        ])
        c1, c2 = st.columns([3, 2])
        with c1:
            st.markdown("### Why this recommendation")
            st.markdown('<div class="dc-box"><ul>' + "".join(f"<li>{ln}</li>" for ln in rec.explanation)
                        + "</ul></div>", unsafe_allow_html=True)
            ui.note("Every line is transparent arithmetic on the forecast. The machine-learning model "
                    "only supplies the demand forecast.")
        with c2:
            st.markdown("### Decision")
            if rec.order_quantity:
                a, r = st.columns(2)
                log = st.session_state.setdefault("decisions", [])
                if a.button("Approve", key=f"ap_{res.scenario}_{res.seed}_{day}", width="stretch"):
                    log.append({"Date": f"{res.dates[day]:%Y-%m-%d}", "Scenario": res.scenario, "Seed": res.seed,
                                "Recommended cartons": rec.order_quantity, "Decision": "Approved"})
                if r.button("Reject", key=f"rj_{res.scenario}_{res.seed}_{day}", width="stretch"):
                    log.append({"Date": f"{res.dates[day]:%Y-%m-%d}", "Scenario": res.scenario, "Seed": res.seed,
                                "Recommended cartons": rec.order_quantity, "Decision": "Rejected"})
            else:
                st.write("No order is recommended on this day.")
            if st.session_state.get("decisions"):
                ui.table(pd.DataFrame(st.session_state["decisions"]))
            ui.note("Demo only: this log is not applied to the simulation, where orders follow the policy "
                    "automatically as in the saved evaluation.")
        st.markdown("### Orders in transit (as known to the buyer on this day)")
        tr = service.orders_in_transit(cfg, res, day)
        if len(tr):
            ui.table(tr, {"Cartons": "{:,.0f}"})
        else:
            st.write("No open orders.")
        ui.note("A supplier delay appears under 'Confirmed arrival' only from the day it is announced.")

# ------------------------------------------------------------------ 2. forecast and inventory
with tab_fc:
    if res is None:
        st.info(EMPTY)
    else:
        P = int(cfg["procurement"]["lead_time_mean_days"]) + cfg["policy"]["review_period_days"]
        fa = service.forecast_vs_actual(res, day, P)
        ui.kpi_row([
            (f"Forecast error, next {fa['period']} days", f"{fa['wape_pct']:.1f}%", "weighted absolute error (WAPE)"),
            (f"Total over {fa['period']} days", f"{fa['bias_pct']:+.1f}%", "forecast minus actual, relative"),
            ("Forecaster", "Random Forest", "out-of-sample, retrained every 60 days"),
        ])
        st.plotly_chart(ui.forecast_chart(fa, res.dates[day]), width="stretch", config={"displaylogo": False})
        ui.note("The grey line is shown only for evaluation; the system never sees it on the review day.")
        st.plotly_chart(ui.inventory_chart(res, day), width="stretch", config={"displaylogo": False})
        ui.note("Dotted vertical line = selected review day. Shaded band = surge or supplier-disruption window.")

# ------------------------------------------------------------------ 3. AS-IS vs TO-BE
with tab_cmp:
    if res is None:
        st.info(EMPTY)
    else:
        ui.banner("<b>SIMULATED, one run only</b> (a single sample of the distribution). The evidence for claims "
                  "is the <i>Saved evaluation (20 seeds)</i> tab. The main baseline is the AS-IS buyer "
                  "<i>without</i> late ordering; the late ordering of today's buyer is our own simulated assumption.")
        cmp_df = service.arm_comparison(res)
        ui.table(cmp_df, {"Stock-out days": "{:,.0f}", "Average stock (cartons)": "{:,.0f}", "Fill rate (%)": "{:.1f}",
                          "Days below 20 days of cover": "{:,.0f}", "Orders placed": "{:,.0f}", "Unmet cartons": "{:,.0f}"})
        k_t, k_n = res.arms["to_be"].kpis, res.arms["as_is_nolate"].kpis
        ds = k_t["stockout_days"] - k_n["stockout_days"]
        dst = k_t["avg_stock"] - k_n["avg_stock"]
        ui.banner(f"In this run, the TO-BE had <b>{ds:+d} stock-out days</b> and <b>{dst:+,.0f} cartons "
                  f"({100 * dst / k_n['avg_stock']:+.0f}%) average stock</b> compared with the AS-IS buyer without "
                  "late ordering. Service and stock must be read together.")
        c1, c2 = st.columns(2)
        c1.plotly_chart(ui.tradeoff_chart(res), width="stretch", config={"displaylogo": False})
        c2.plotly_chart(ui.curves_chart(res), width="stretch", config={"displaylogo": False})
        ui.note(f"Window: days {res.lo}-{res.hi - 1} ({res.hi - res.lo} days). 'Stock-out day' = a day with any unmet "
                "carton requirement. Fill rate and unmet cartons are measured on the requirement (lost, not backlogged).")

# ------------------------------------------------------------------ 4. saved evaluation
with tab_saved:
    saved, missing = service.load_saved(ROOT / "outputs")
    if missing:
        st.warning("Saved results not found: " + ", ".join(missing) +
                   ". Create them with `python compare_policies.py --fresh` (about 20-30 minutes).")
    else:
        names, labels = policy_names(cfg), service.short_labels(cfg)
        seeds = sorted(saved["raw"]["seed"].unique())
        ui.banner(f"<b>SIMULATED, saved run</b>: {len(seeds)} held-out seeds ({seeds[0]}-{seeds[-1]}), "
                  "four scenarios, one 305-day window each. Read from <code>outputs/</code>; nothing is recomputed here.")
        sc = st.selectbox("Scenario", SCENARIOS, index=SCENARIOS.index(scenario),
                          format_func=lambda s: service.SCENARIO_LABELS[s], key="saved_sc")
        st.markdown("### Policies compared (mean over seeds)")
        ui.table(service.arms_for_display(saved["arms"], sc, labels),
                 {"Stock-out days": "{:.1f}", "Average stock (cartons)": "{:,.0f}", "Fill rate (%)": "{:.1f}",
                  "Days below 20 days of cover": "{:.1f}", "Orders": "{:.1f}"})
        st.markdown("### Paired differences, seed by seed")
        ui.table(service.paired_for_display(saved["paired"], sc, labels), {"Δ average stock (cartons)": "{:+,.0f}"})
        ui.note("Negative = fewer stock-out days for the first policy. The CI covers variation across simulated seeds, "
                "not the real world. p-values are descriptive: 24 comparisons, 20 seeds, uncorrected.")
        st.markdown("### Stock needed to reach at most 2 stock-out days")
        ui.table(service.needed_for_display(saved["needed"], sc),
                 {"Seeds reaching target": "{:.0f}", "Δ stock needed (cartons)": "{:+,.0f}"})
        ui.note("For each seed, the smallest average stock among the sweep settings that reaches the target "
                "(hindsight-tuned, so optimistic for both). Only seeds where both policies reached it are paired.")
        c1, c2 = st.columns(2)
        c1.plotly_chart(ui.restyle_frontier(frontier_chart(saved["summary"], names)), width="stretch", config={"displaylogo": False})
        c2.plotly_chart(ui.seed_dots_chart(saved["raw"], sc, names, labels), width="stretch",
                        config={"displaylogo": False})

# ------------------------------------------------------------------ 5. assumptions and limits
with tab_assume:
    prc, hp, pol, sc_cfg = cfg["procurement"], cfg["history_policy"], cfg["policy"], cfg["scenarios"]
    st.markdown("### What is simulated")
    st.markdown(
        f"- Everything on every tab is **synthetic**: demand, production, cartons, suppliers and policies. No real operational data.\n"
        f"- Supplier lead time: mean **{prc['lead_time_mean_days']} days**, standard deviation **{prc['lead_time_std_days']} days** (assumed).\n"
        f"- AS-IS buyer: orders when stock plus open orders fall below **{hp['reorder_point_days_cover']} days** of cover, "
        f"up to {hp['order_up_to_days_cover']} days; with probability **{hp['late_order_probability']:.0%}** an order is "
        f"placed **{hp['late_order_delay_days'][0]}-{hp['late_order_delay_days'][1]} days late**. This lateness is our assumption, not an observed fact.\n"
        f"- TO-BE: weekly review, service level **{pol['service_level']:.0%}**, order batches of {pol['batch_days_of_cover']} days of demand.\n"
        f"- Surge: +{round(100 * (sc_cfg['surge_multiplier'] - 1))}% demand for {sc_cfg['surge_duration_days']} days; "
        f"supplier disruption: {sc_cfg['supplier_disruption_duration_days']} days, delay {sc_cfg['supplier_disruption_delay_days'][0]}-{sc_cfg['supplier_disruption_delay_days'][1]} days, "
        f"probability {sc_cfg['supplier_disruption_probability']:.0%} per exposed order.")
    st.markdown("### Assumptions that favour the TO-BE")
    st.markdown("- Orders are applied immediately (no approval delay in the headline arm).\n"
                "- It knows the lead-time distribution, sees the 28-day production plan, and reads the uncensored carton requirement.\n"
                "- Suppliers announce delays (this assumption is switched off in one saved control arm).\n"
                "- It holds more stock than the AS-IS buyer; part of the service gain is paid for with that stock.")
    st.markdown("### What we do not claim")
    st.markdown("- No claim about real-world performance, cost or working-capital savings.\n"
                "- No claim that the machine-learning model is responsible for the improvement: a seasonal-naive forecast gave similar service in the saved evaluation.\n"
                "- No claim of superiority over a well-tuned simple ordering rule.\n"
                "- The gap to *today's* buyer is inflated by the assumed late ordering; the buyer without lateness is the fairer baseline.\n"
                "- A single run (this tab set) is one sample; the saved 20-seed evaluation shows the spread.")
    st.markdown("### Other limits")
    st.markdown("- Unmet demand is lost, not backlogged; the carton requirement does not react to stock-outs.\n"
                "- One carton type, one stock point; depot rebalancing is future work.\n"
                "- Evaluation window: 305 days after a 3-year warm-up; events always start on the same day.")