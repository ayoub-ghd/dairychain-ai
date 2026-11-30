"""
Stage 7 runner: AS-IS vs TO-BE under the four scenarios, over several random seeds. SIMULATED data only.

Run:   python compare_policies.py            (n_replications from config.yaml, ~5-10 minutes)
       python compare_policies.py --seeds 2  (quick look)
       python compare_policies.py --fresh    (ignore results of an earlier run)
Writes outputs/comparison_*.csv and outputs/frontier.html
"""
from __future__ import annotations

import argparse
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_generation.generator import SCENARIOS, load_config
from modules.evaluation import headline, policy_names, run_all, summarize

SHOW = ["stockout_days", "unmet_cartons", "fill_rate_%", "lost_production_l", "avg_stock", "orders",
        "recovery_days"]


def frontier_chart(summary, names) -> go.Figure:
    fig = make_subplots(rows=2, cols=2, subplot_titles=[s.replace("_", " ") for s in SCENARIOS],
                        shared_xaxes=False, vertical_spacing=0.14)
    for i, sc in enumerate(SCENARIOS):
        r, c = divmod(i, 2)
        g = summary[summary["scenario"] == sc]
        for kind, label, color in (("as_is", "AS-IS re-tuned (trigger 50-100 days)", "#B45F06"),
                                   ("to_be", "TO-BE (service level 80-99%)", "#1F6FEB")):
            sub = g[g["policy"].str.startswith(kind)].sort_values("avg_stock")
            fig.add_trace(go.Scatter(x=sub["avg_stock"] / 1e6, y=sub["stockout_days"], mode="lines+markers",
                                     name=label, line=dict(color=color), text=sub["policy"],
                                     showlegend=(i == 0)), row=r + 1, col=c + 1)
        cur = g[g["policy"] == names["asis_current"]]
        fig.add_trace(go.Scatter(x=cur["avg_stock"] / 1e6, y=cur["stockout_days"], mode="markers",
                                 marker=dict(size=14, symbol="star", color="#B45F06"),
                                 name="AS-IS as it is today", showlegend=(i == 0)), row=r + 1, col=c + 1)
        fig.update_xaxes(title_text="average stock (million cartons)", row=r + 1, col=c + 1)
        fig.update_yaxes(title_text="stock-out days / year", row=r + 1, col=c + 1)
    fig.update_layout(height=760, title="SIMULATED DATA - service vs stock: lower-left is better")
    return fig


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=None)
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
    raw = run_all(cfg, n_seeds, raw_csv, SCENARIOS)
    summary = summarize(raw)
    head = headline(raw, names)

    import pandas as pd
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    lo = cfg["forecasting"]["train_days"]
    print(f"\n=== SIMULATED DATA | evaluation year = days {lo}..{cfg['simulation']['n_days'] - 60 - 1} | "
          f"mean over {raw['seed'].nunique()} seeds ===")
    for sc in SCENARIOS:
        g = summary[(summary['scenario'] == sc) & summary["policy"].isin([names["asis_current"], names["control"], names["tobe_headline"]])]
        print(f"\n--- {sc} ---")
        print(g[["policy"] + SHOW].round(1).to_string(index=False))
    print("\n=== Headline: TO-BE vs today's AS-IS buyer (paired by seed) ===")
    print(head.round(1).T.to_string(header=False))
    summary.to_csv(out / "comparison_summary.csv", index=False)
    head.to_csv(out / "comparison_headline.csv", index=False)
    frontier_chart(summary, names).write_html(out / "frontier.html")
    print("\nSaved outputs/comparison_summary.csv, comparison_headline.csv, comparison_raw.csv, frontier.html")


if __name__ == "__main__":
    main()