"""Styling helpers and chart builders for the dashboard. ALL CHARTS SHOW SIMULATED DATA."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

NAVY, BLUE, SKY = "#002855", "#00629B", "#6FA8D6"           # deep navy (section site theme colour) + IEEE-style blue
RUST, GREY, STEEL = "#D9822B", "#7C8AA0", "#4F8FC0"          # AS-IS today (amber), AS-IS no late (slate), reorder line
INK, MUTED, LINE, PANEL = "#0B1F3A", "#51607A", "rgba(255,255,255,0.75)", "#EAF1F8"
RISK_COLORS = {"LOW": "#2F7D5B", "MEDIUM": "#B7791F", "HIGH": "#C2571A", "CRITICAL": "#A32626"}
FONT = "Inter, 'Segoe UI Variable', 'Segoe UI', Arial, sans-serif"
GLASS = ("background: rgba(255,255,255,0.58); backdrop-filter: blur(16px) saturate(150%); "
         "-webkit-backdrop-filter: blur(16px) saturate(150%); border: 1px solid rgba(255,255,255,0.8); "
         "box-shadow: 0 8px 28px rgba(0,40,85,0.10);")


def _font_face() -> str:
    try:
        from dashboard._font import INTER_WOFF2_B64
        return ("@font-face { font-family: 'Inter'; font-style: normal; font-weight: 100 900; font-display: swap; "
                f"src: url(data:font/woff2;base64,{INTER_WOFF2_B64}) format('woff2'); }}")
    except Exception:          # font file missing: fall back to the system font stack
        return ""


def _css() -> str:
    return _font_face() + f"""
html, body, .stApp, [class*="css"], button, input, textarea, select, [data-baseweb] {{ font-family: {FONT} !important; }}
.stApp {{ background:
  radial-gradient(900px 500px at 8% -5%, rgba(0,98,155,0.16), transparent 60%),
  radial-gradient(800px 500px at 100% 0%, rgba(111,168,214,0.22), transparent 55%),
  radial-gradient(900px 600px at 70% 105%, rgba(0,40,85,0.10), transparent 60%),
  linear-gradient(180deg, #F4F8FC 0%, #E9F0F8 100%); background-attachment: fixed; }}
header[data-testid="stHeader"] {{ background: transparent; }}
.block-container {{ padding-top: 1.0rem; padding-bottom: 2rem; max-width: 1400px; }}
footer {{ visibility: hidden; }}
section[data-testid="stSidebar"] {{ {GLASS} border-right: 1px solid rgba(255,255,255,0.8); border-radius: 0; }}
section[data-testid="stSidebar"] > div {{ background: transparent; }}
h1, h2, h3 {{ color: {INK}; font-weight: 650; letter-spacing: -0.01em; }}
div[data-testid="stMarkdownContainer"] h3 {{ font-size: 1.0rem; font-weight: 650; margin: 0.9rem 0 0.4rem 0; padding: 0; color: {INK}; }}
.dc-header {{ background: linear-gradient(100deg, {NAVY} 0%, #0A3F73 60%, {BLUE} 100%); color: #fff; padding: 12px 20px;
  display: flex; justify-content: space-between; align-items: center; margin-bottom: 14px; border-radius: 14px;
  box-shadow: 0 8px 24px rgba(0,40,85,0.22); border: 1px solid rgba(255,255,255,0.25); }}
.dc-header .t {{ font-size: 1.08rem; font-weight: 650; letter-spacing: -0.01em; }}
.dc-header .s {{ font-size: .78rem; opacity: .85; margin-left: 12px; font-weight: 400; }}
.dc-tag {{ background: rgba(255,255,255,0.14); border: 1px solid rgba(255,255,255,0.55); border-radius: 999px;
  padding: 3px 12px; font-size: .70rem; letter-spacing: .9px; font-weight: 600; backdrop-filter: blur(6px); }}
.dc-kpi {{ {GLASS} border-radius: 14px; padding: 11px 14px; }}
.dc-kpi .l {{ font-size: .68rem; text-transform: uppercase; letter-spacing: .6px; color: {MUTED}; font-weight: 550; }}
.dc-kpi .v {{ font-size: 1.45rem; font-weight: 650; color: {INK}; font-variant-numeric: tabular-nums; line-height: 1.3; letter-spacing: -0.02em; }}
.dc-kpi .n {{ font-size: .74rem; color: {MUTED}; }}
.dc-box {{ {GLASS} border-radius: 14px; padding: 10px 18px; font-size: .92rem; }}
.dc-box li {{ margin-bottom: 3px; }}
.dc-note {{ font-size: .80rem; color: {MUTED}; }}
.dc-banner {{ {GLASS} border-left: 4px solid {BLUE}; border-radius: 12px; padding: 9px 14px; font-size: .85rem; margin: 4px 0 10px 0; }}
.dc-wrap {{ {GLASS} border-radius: 14px; overflow-x: auto; margin: 4px 0 8px 0; }}
.dc-table {{ border-collapse: collapse; width: 100%; font-size: .85rem; }}
.dc-table th {{ background: rgba(0,40,85,0.06); color: {MUTED}; font-weight: 600; text-align: left; padding: 8px 12px;
  border-bottom: 1px solid rgba(0,40,85,0.10); white-space: nowrap; }}
.dc-table td {{ padding: 7px 12px; border-bottom: 1px solid rgba(0,40,85,0.06); color: {INK}; }}
.dc-table tr:last-child td {{ border-bottom: none; }}
.dc-table .n {{ text-align: right; font-variant-numeric: tabular-nums; }}
div[data-testid="stPlotlyChart"] {{ {GLASS} border-radius: 14px; padding: 6px 8px; }}
div[data-baseweb="tab-list"] {{ {GLASS} border-radius: 12px; padding: 4px 6px; gap: 2px; }}
button[data-baseweb="tab"] {{ border-radius: 9px; }}
div[data-baseweb="tab-highlight"] {{ background: {BLUE}; height: 3px; border-radius: 3px; }}
div[data-baseweb="select"] > div, div[data-testid="stNumberInput"] input, div[data-testid="stNumberInputContainer"] {{
  background: rgba(255,255,255,0.7) !important; border-radius: 10px !important; }}
div[data-testid="stStatus"], div[data-testid="stExpander"] {{ {GLASS} border-radius: 12px; }}
button[kind="primary"] {{ background: linear-gradient(100deg, {NAVY}, {BLUE}); border: none; border-radius: 10px; font-weight: 600;
  box-shadow: 0 4px 14px rgba(0,40,85,0.25); }}
button[kind="secondary"] {{ background: rgba(255,255,255,0.7); border: 1px solid rgba(0,40,85,0.18); border-radius: 10px; }}
"""


def inject_css() -> None:
    st.markdown(f"<style>{_css()}</style>", unsafe_allow_html=True)


def header() -> None:
    st.markdown('<div class="dc-header"><div><span class="t">DairyChain AI</span>'
                '<span class="s">Packaging supply planning &middot; decision support</span></div>'
                '<div class="dc-tag">SIMULATED DATA</div></div>', unsafe_allow_html=True)


def kpi(label: str, value: str, note: str = "", color: str | None = None) -> str:
    style = f' style="color:{color}"' if color else ""
    return (f'<div class="dc-kpi"><div class="l">{label}</div><div class="v"{style}>{value}</div>'
            f'<div class="n">{note}&nbsp;</div></div>')


def kpi_row(items: list[tuple]) -> None:
    for col, it in zip(st.columns(len(items)), items):
        col.markdown(kpi(*it), unsafe_allow_html=True)


def banner(text: str) -> None:
    st.markdown(f'<div class="dc-banner">{text}</div>', unsafe_allow_html=True)


def note(text: str) -> None:
    st.markdown(f'<div class="dc-note">{text}</div>', unsafe_allow_html=True)


def table(df: pd.DataFrame, formats: dict | None = None) -> None:
    """Plain HTML table (does not need pyarrow, which Streamlit's own dataframe widget requires)."""
    import html
    formats = formats or {}
    head = "".join(f'<th class="{"n" if c in formats else ""}">{html.escape(str(c))}</th>' for c in df.columns)
    body = []
    for _, row in df.iterrows():
        cells = []
        for c in df.columns:
            v = row[c]
            if v is None or (isinstance(v, float) and np.isnan(v)) or v is pd.NaT:
                txt = "&mdash;"
            elif c in formats:
                txt = formats[c].format(v)
            else:
                txt = html.escape(str(v))
            cells.append(f'<td class="{"n" if c in formats else ""}">{txt}</td>')
        body.append("<tr>" + "".join(cells) + "</tr>")
    st.markdown('<div class="dc-wrap"><table class="dc-table"><thead><tr>' + head + "</tr></thead><tbody>"
                + "".join(body) + "</tbody></table></div>", unsafe_allow_html=True)


def fmt(x: float, digits: int = 0) -> str:
    return f"{x:,.{digits}f}"


# ---------------------------------------------------------------- charts
def style_fig(fig: go.Figure, title: str, height: int = 380, hover: str = "x unified") -> go.Figure:
    fig.update_layout(template="simple_white", height=height, hovermode=hover,
                      title=dict(text=title, font=dict(size=14, color=INK), x=0, xanchor="left"),
                      margin=dict(l=55, r=20, t=50, b=85), font=dict(family=FONT, size=12, color=INK),
                      legend=dict(orientation="h", yanchor="top", y=-0.2, x=0),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    fig.update_xaxes(showgrid=False, linecolor="rgba(0,40,85,0.25)")
    fig.update_yaxes(gridcolor="rgba(0,40,85,0.08)", linecolor="rgba(0,40,85,0.25)", zeroline=False)
    return fig


def _event_and_day(fig, res, day=None):
    if res.event:
        fig.add_vrect(x0=res.dates[res.event[0]], x1=res.dates[res.event[1] - 1], fillcolor="rgba(0,98,155,0.10)",
                      opacity=1, line_width=0, layer="below",
                      annotation_text="event window", annotation_position="top left",
                      annotation_font=dict(size=10, color=MUTED))
    if day is not None:
        fig.add_shape(type="line", x0=res.dates[day], x1=res.dates[day], y0=0, y1=1, yref="paper",
                      line=dict(color=INK, width=1, dash="dot"))


def forecast_chart(fa: dict, day_date) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=fa["dates"], y=fa["actual"], name="Actual requirement (known only afterwards)",
                             line=dict(color=GREY, width=1.6)))
    fig.add_trace(go.Scatter(x=fa["dates"], y=fa["forecast"], name="Forecast made on the review day",
                             line=dict(color=BLUE, width=2)))
    fig.update_yaxes(title_text="cartons / day", rangemode="tozero")
    return style_fig(fig, f"Forecast vs actual, next {len(fa['forecast'])} days from {day_date:%d %b %Y} (SIMULATED)")


def inventory_chart(res, day: int) -> go.Figure:
    arm = res.arms["to_be"]
    d = arm.daily.iloc[res.lo:res.hi]
    fig = go.Figure()
    _event_and_day(fig, res, day)
    fig.add_trace(go.Scatter(x=d["date"], y=d["stock_end_of_day"], name="TO-BE stock on hand",
                             line=dict(color=BLUE, width=2)))
    days = sorted(res.recs)
    fig.add_trace(go.Scatter(x=[res.dates[k] for k in days], y=[res.recs[k].reorder_point for k in days],
                             name="Reorder point (TO-BE)", line=dict(color=STEEL, width=1.4, dash="dash", shape="hv")))
    o = arm.orders
    o = o[(o["order_date"] >= d["date"].iloc[0]) & (o["order_date"] <= d["date"].iloc[-1])]
    stock_at = d.set_index("date")["stock_end_of_day"]
    fig.add_trace(go.Scatter(x=o["order_date"], y=stock_at.reindex(o["order_date"]).to_numpy(), mode="markers",
                             name="Order placed", marker=dict(symbol="triangle-up", size=9, color=BLUE),
                             customdata=o["order_quantity"],
                             hovertemplate="order %{customdata:,} cartons<extra></extra>"))
    so = d[d["unmet_demand"] > 0]
    if len(so):
        fig.add_trace(go.Scatter(x=so["date"], y=np.zeros(len(so)), mode="markers", name="Stock-out day",
                                 marker=dict(symbol="x", size=8, color=RISK_COLORS["CRITICAL"])))
    fig.update_yaxes(title_text="cartons", rangemode="tozero")
    return style_fig(fig, "TO-BE inventory over the evaluation window (SIMULATED)", height=400)


def curves_chart(res) -> go.Figure:
    colors = {"as_is": RUST, "as_is_nolate": GREY, "to_be": BLUE}
    fig = go.Figure()
    _event_and_day(fig, res)
    for key in ("as_is", "as_is_nolate", "to_be"):
        a = res.arms[key]
        d = a.daily.iloc[res.lo:res.hi]
        fig.add_trace(go.Scatter(x=d["date"], y=d["stock_end_of_day"], name=a.label,
                                 line=dict(color=colors[key], width=2 if key == "to_be" else 1.4)))
    fig.update_yaxes(title_text="stock on hand (cartons)", rangemode="tozero")
    return style_fig(fig, "Stock on hand, same simulated world, three policies (SIMULATED)", height=400)


def tradeoff_chart(res) -> go.Figure:
    colors = {"as_is": RUST, "as_is_nolate": GREY, "to_be": BLUE}
    fig = go.Figure()
    for key in ("as_is", "as_is_nolate", "to_be"):
        a = res.arms[key]
        fig.add_trace(go.Scatter(x=[a.kpis["avg_stock"] / 1e6], y=[a.kpis["stockout_days"]], mode="markers",
                                 name=a.label, marker=dict(size=13, color=colors[key], line=dict(width=1, color=INK))))
    fig.update_xaxes(title_text="average stock (million cartons)")
    fig.update_yaxes(title_text="stock-out days", rangemode="tozero")
    fig = style_fig(fig, "Service against stock: lower-left is better (SIMULATED, one run)", height=400, hover="closest")
    fig.update_layout(legend=dict(orientation="v", yanchor="top", y=-0.28, x=0), margin=dict(l=55, r=20, t=50, b=130))
    return fig


def seed_dots_chart(raw: pd.DataFrame, scenario: str, names: dict, labels: dict) -> go.Figure:
    colors = {names["asis_current"]: RUST, names["asis_nolate_current"]: GREY, names["tobe_headline"]: BLUE}
    fig = go.Figure()
    g = raw[raw["scenario"] == scenario]
    for i, (pol, c) in enumerate(colors.items()):
        s = g[g["policy"] == pol].sort_values("seed")
        jitter = (np.arange(len(s)) - len(s) / 2) / max(len(s), 1) * 0.35
        fig.add_trace(go.Scatter(x=np.full(len(s), i) + jitter, y=s["stockout_days"], mode="markers",
                                 name=labels[pol], marker=dict(color=c, size=7, opacity=0.8), customdata=s["seed"],
                                 hovertemplate="seed %{customdata}: %{y} stock-out days<extra></extra>"))
        fig.add_trace(go.Scatter(x=[i], y=[s["stockout_days"].mean()], mode="markers", showlegend=False,
                                 marker=dict(symbol="line-ew", size=34, color=INK, line=dict(width=2, color=INK)),
                                 hovertemplate=f"mean {s['stockout_days'].mean():.1f}<extra></extra>"))
    fig.update_xaxes(tickvals=list(range(len(colors))), ticktext=[labels[p] for p in colors], range=[-0.6, len(colors) - 0.4])
    fig.update_yaxes(title_text="stock-out days per 305-day window", rangemode="tozero")
    return style_fig(fig, "Stock-out days by seed (each dot = one simulated seed, bar = mean) (SIMULATED)",
                     height=380, hover="closest")


def restyle_frontier(fig: go.Figure) -> go.Figure:
    """Give the saved frontier chart (built in compare_policies.py) the dashboard colours and glass background."""
    remap = {"#B45F06": RUST, "#7F7F7F": GREY, "#1F6FEB": BLUE}
    for tr in fig.data:
        if getattr(tr, "line", None) is not None and tr.line.color in remap:
            tr.line.color = remap[tr.line.color]
        if getattr(tr, "marker", None) is not None and tr.marker.color in remap:
            tr.marker.color = remap[tr.marker.color]
    fig.update_layout(template="simple_white", font=dict(family=FONT, size=12, color=INK),
                      plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="top", y=-0.12, x=0))
    fig.update_xaxes(gridcolor="rgba(0,40,85,0.08)")
    fig.update_yaxes(gridcolor="rgba(0,40,85,0.08)")
    return fig