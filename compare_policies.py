"""
Stage 7 runner: AS-IS vs TO-BE under the four scenarios, over HELD-OUT random seeds. SIMULATED data only.

Run:   python compare_policies.py                      (20 seeds from config.yaml, 20-30 minutes, resumable)
       python compare_policies.py --seeds 2 --first-seed 5000 --fresh    (quick smoke test, other seeds)
       python compare_policies.py --fresh              (ignore results of an earlier run)
Writes outputs/comparison_*.csv and outputs/frontier.html
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_generation.generator import SCENARIOS, load_config
from modules.evaluation import (arms_table, paired_table, policy_names, run_all, stock_needed,
                                summarize)

SHOW = ["stockout_days", "unmet_cartons", "fill_rate_%", "avg_stock", "days_below_cover", "orders"]


def frontier_chart(summary, names) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, subplot_titles=[s.replace("_", " ") for s in SCENARIOS],
                        vertical_spacing=0.14)
    lines = (("as_is", "AS-IS, trigger swept (with simulated late ordering)", "#B45F06", "solid"),
             ("as_is_nolate", "AS-IS, trigger swept, NO late ordering", "#7F7F7F", "dash"),
             ("to_be", "TO-BE, service level swept", "#1F6FEB", "solid"))
    points = ((names["asis_current"], "AS-IS as it is today", "star", "#B45F06"),
              (names["tobe_headline"], "TO-BE (95% service level)", "star", "#1F6FEB"))
    for i, sc in enumerate(SCENARIOS):
        r, c = divmod(i, 2)
        g = summary[summary["scenario"] == sc]
        for kind, label, color, dash in lines:
            sub = g[g["kind"] == kind].sort_values("avg_stock")
            fig.add_trace(go.Scatter(x=sub["avg_stock"] / 1e6, y=sub["stockout_days"], mode="lines+markers",
                                     name=label, line=dict(color=color, dash=dash), text=sub["policy"],
                                     showlegend=(i == 0)), row=r + 1, col=c + 1)
        for pol, label, sym, color in points:
            p = g[g["policy"] == pol]
            fig.add_trace(go.Scatter(x=p["avg_stock"] / 1e6, y=p["stockout_days"], mode="markers",
                                     marker=dict(size=15, symbol=sym, color=color,
                                                 line=dict(width=1, color="black")),
                                     name=label, showlegend=(i == 0)), row=r + 1, col=c + 1)
        fig.update_xaxes(title_text="average stock (million cartons)", row=r + 1, col=c + 1)
        fig.update_yaxes(title_text="stock-out days / year", row=r + 1, col=c + 1)
    fig.update_layout(height=780, title="SIMULATED DATA - service vs stock, mean over held-out seeds: lower-left is better")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=None)
    ap.add_argument("--first-seed", type=int, default=None)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()
    cfg = load_config()
    n_seeds = args.seeds or cfg["evaluation"]["n_replications"]
    out = Path("outputs")
    out.mkdir(exist_ok=True)
    raw_csv = out / "comparison_raw.csv"
    if args.fresh and raw_csv.exists():
        raw_csv.unlink()
    names = policy_names(cfg)
    raw = run_all(cfg, n_seeds, raw_csv, SCENARIOS, first_seed=args.first_seed)
    summary = summarize(raw)
    arms = arms_table(raw, names)
    pair = paired_table(raw, names, SCENARIOS)
    need = stock_needed(raw, cfg["evaluation"]["target_stockout_days"], SCENARIOS)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    lo = cfg["forecasting"]["train_days"]
    seeds = sorted(raw["seed"].unique())
    print(f"\n=== SIMULATED DATA | evaluation year = days {lo}..{cfg['simulation']['n_days'] - 60 - 1} | "
          f"{len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), mean per policy ===")
    for sc in SCENARIOS:
        print(f"\n--- {sc} ---")
        print(arms[arms["scenario"] == sc][["policy"] + SHOW].round(1).to_string(index=False))
    print("\n=== Paired comparisons on stock-out days (negative = first policy better) ===")
    print(pair.round(2).to_string(index=False))
    print(f"\n=== Average stock needed to reach <= {cfg['evaluation']['target_stockout_days']} stock-out days "
          "(smallest sweep setting that gets there, per seed) ===")
    print(need.round(0).to_string(index=False))
    summary.to_csv(out / "comparison_summary.csv", index=False)
    arms.to_csv(out / "comparison_arms.csv", index=False)
    pair.to_csv(out / "comparison_paired.csv", index=False)
    need.to_csv(out / "comparison_stock_needed.csv", index=False)
    frontier_chart(summary, names).write_html(out / "frontier.html")
    print("\nSaved outputs/comparison_raw/summary/arms/paired/stock_needed.csv and frontier.html")


if __name__ == "__main__":
    main()