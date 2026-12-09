"""Plotly chart builders with one consistent, data-first style.

Categorical colours follow a fixed order (validated palette from the dataviz
reference set); text stays in neutral greys; grids are light; one y-axis per chart.
"""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#8a8a8a"
TEXT = "#666666"


def _style(fig: go.Figure, title: str, y_title: str, height: int = 340, x_title: str = "Year") -> go.Figure:
    fig.update_layout(
        title=dict(text=title, x=0, xanchor="left", font=dict(size=15)),
        height=height,
        margin=dict(l=10, r=10, t=50, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title=None),
        font=dict(color=TEXT),
    )
    fig.update_xaxes(title=x_title, showgrid=False, zeroline=False)
    fig.update_yaxes(
        title=y_title,
        gridcolor="rgba(128,128,128,0.18)",
        zeroline=True,
        zerolinecolor="rgba(128,128,128,0.4)",
        separatethousands=True,
    )
    return fig


def lines(
    df: pd.DataFrame, x: str, series: dict[str, str], title: str, y_title: str, dashed: set[str] | None = None
) -> go.Figure:
    """series: {column: display name}. Columns in `dashed` are drawn dotted (e.g. real values)."""
    fig = go.Figure()
    for i, (col, name) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=df[x],
                y=df[col],
                name=name,
                mode="lines",
                line=dict(
                    color=PALETTE[i % len(PALETTE)], width=2, dash="dot" if dashed and col in dashed else "solid"
                ),
            )
        )
    return _style(fig, title, y_title)


def fan(fan_df: pd.DataFrame, title: str, y_title: str, target: float | None = None) -> go.Figure:
    """P5-P95 and P10-P90 bands with the median line."""
    fig = go.Figure()
    blue = PALETTE[0]
    for lo, hi, alpha in (("P5", "P95", 0.12), ("P10", "P90", 0.22)):
        fig.add_trace(
            go.Scatter(x=fan_df["Year"], y=fan_df[hi], line=dict(width=0), showlegend=False, hoverinfo="skip")
        )
        fig.add_trace(
            go.Scatter(
                x=fan_df["Year"],
                y=fan_df[lo],
                fill="tonexty",
                line=dict(width=0),
                fillcolor=f"rgba(37,125,224,{alpha})",
                name=f"{lo}-{hi}",
            )
        )
    fig.add_trace(go.Scatter(x=fan_df["Year"], y=fan_df["P50"], name="Median", line=dict(color=blue, width=2)))
    if target:
        fig.add_hline(
            y=target,
            line=dict(color=NEUTRAL, dash="dash", width=1),
            annotation_text="Target",
            annotation_position="top left",
        )
    return _style(fig, title, y_title)


def stacked_area(df: pd.DataFrame, x: str, series: dict[str, str], title: str, y_title: str) -> go.Figure:
    fig = go.Figure()
    for i, (col, name) in enumerate(series.items()):
        fig.add_trace(
            go.Scatter(
                x=df[x],
                y=df[col],
                name=name,
                mode="lines",
                stackgroup="one",
                line=dict(width=0.5, color=PALETTE[i % len(PALETTE)]),
            )
        )
    return _style(fig, title, y_title)


def bars(
    df: pd.DataFrame,
    x: str,
    series: dict[str, str],
    title: str,
    y_title: str,
    stacked: bool = False,
    x_title: str = "Year",
    height: int = 320,
) -> go.Figure:
    fig = go.Figure()
    for i, (col, name) in enumerate(series.items()):
        fig.add_trace(go.Bar(x=df[x], y=df[col], name=name, marker_color=PALETTE[i % len(PALETTE)]))
    fig.update_layout(barmode="relative" if stacked else "group", bargap=0.25)
    return _style(fig, title, y_title, height=height, x_title=x_title)


def hbar(labels: list[str], values: list[float], title: str, x_title: str, height: int = 260) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=PALETTE[0],
            text=[f"{v:,.0f}" for v in values],
            textposition="auto",
        )
    )
    fig = _style(fig, title, "", height=height, x_title=x_title)
    fig.update_layout(hovermode="closest", showlegend=False)
    fig.update_yaxes(autorange="reversed", gridcolor="rgba(0,0,0,0)")
    fig.update_xaxes(separatethousands=True)
    return fig


def waterfall(labels: list[str], values: list[float], title: str, y_title: str) -> go.Figure:
    """Cash-flow bridge: each line item, then the total."""
    fig = go.Figure(
        go.Waterfall(
            x=labels + ["Free cash flow"],
            y=values + [0],
            measure=["relative"] * len(values) + ["total"],
            increasing=dict(marker=dict(color=PALETTE[2])),
            decreasing=dict(marker=dict(color=PALETTE[1])),
            totals=dict(marker=dict(color=PALETTE[0])),
            connector=dict(line=dict(color="rgba(128,128,128,0.4)", width=1)),
        )
    )
    fig = _style(fig, title, y_title, height=360, x_title="")
    fig.update_layout(hovermode="closest", showlegend=False)
    return fig


def histogram(values, title: str, x_title: str, target: float | None = None) -> go.Figure:
    fig = go.Figure(go.Histogram(x=values, nbinsx=50, marker_color=PALETTE[0]))
    if target:
        fig.add_vline(x=target, line=dict(color=NEUTRAL, dash="dash"), annotation_text="Target")
    fig = _style(fig, title, "Paths", x_title=x_title)
    fig.update_layout(hovermode="closest", showlegend=False, bargap=0.05)
    return fig
