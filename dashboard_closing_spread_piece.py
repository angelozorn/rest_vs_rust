#!/usr/bin/env python3
"""
Closing spread context for bye teams (piece 5 HTML for the dashboard).
Keeps the betting angle light: market expectation as one benchmark for “flat vs sharp.”
"""

from __future__ import annotations

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
except ImportError:
    go = None  # type: ignore

REQUIRED_COLS = (
    "closing_spread_margin_vs_expected",
    "closing_spread_beat_expectation",
    "closing_spread_expected_margin_team",
)


def _fig_to_html(fig: "go.Figure", div_id: str, include_plotlyjs: bool | str) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        div_id=div_id,
        config={"displayModeBar": True, "responsive": True},
    )


def _bye_divisional_subset(df: pd.DataFrame) -> pd.DataFrame:
    bye = pd.to_numeric(df.get("bye"), errors="coerce").fillna(0).astype(int).eq(1)
    rnd = df["first_playoff_round"].astype(str).str.strip().eq("Division")
    ok = df["closing_spread_margin_vs_expected"].notna()
    b = df.loc[bye & rnd & ok].copy()
    db = pd.to_numeric(b.get("double_bye"), errors="coerce").fillna(0).astype(int)
    b["bye_bucket"] = np.where(db.eq(1), "Double bye", "Bye only")
    return b


def _fig_margin_vs_market(b: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    order = ("Double bye", "Bye only")
    colors = {"Double bye": "#16a34a", "Bye only": "#ea580c"}
    for name in order:
        y = b.loc[b["bye_bucket"] == name, "closing_spread_margin_vs_expected"].dropna()
        fig.add_trace(
            go.Box(
                y=y,
                name=name,
                marker_color=colors[name],
                boxmean=True,
                hovertemplate="%{y:.1f} pts vs market<extra></extra>",
            )
        )
    fig.add_hline(y=0, line_dash="dash", line_color="#94a3b8", annotation_text="Right on the number")
    fig.update_layout(
        title="Divisional opener — points above or below the closing spread",
        yaxis_title="Actual margin minus expected margin (points)",
        xaxis_title="",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=420,
        showlegend=False,
        margin=dict(t=88, b=60),
    )
    ann = []
    for name in order:
        n = (b["bye_bucket"] == name).sum()
        ann.append(
            dict(
                text=f"n = {n}",
                xref="x",
                yref="paper",
                x=name,
                y=1.06,
                showarrow=False,
                font=dict(size=11, color="#64748b"),
                xanchor="center",
            )
        )
    fig.update_layout(annotations=ann)
    return fig


def _fig_beat_rate(b: pd.DataFrame) -> go.Figure:
    order = ("Double bye", "Bye only")
    colors = {"Double bye": "#16a34a", "Bye only": "#ea580c"}
    labels, rates, texts = [], [], []
    for name in order:
        sub = b.loc[b["bye_bucket"] == name, "closing_spread_beat_expectation"].dropna()
        tot = len(sub)
        if tot == 0:
            labels.append(name)
            rates.append(0.0)
            texts.append("n=0")
            continue
        hits = int((sub == 1).sum())
        labels.append(name)
        rates.append(hits / tot)
        texts.append(f"{hits}-{tot - hits}<br>(n={tot})")
    ymax = max(rates) if rates else 0.5
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=rates,
            marker_color=[colors[k] for k in labels],
            text=texts,
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y:.0%}<extra></extra>",
        )
    )
    fig.add_hline(y=0.5, line_dash="dot", line_color="#94a3b8", annotation_text="Coin flip")
    fig.update_layout(
        title="Share of divisional openers that beat the closing number",
        yaxis_title="Share of games",
        yaxis_tickformat=".0%",
        yaxis=dict(range=[0, min(1.12, ymax * 1.35 + 0.1)]),
        xaxis_title="",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=380,
        margin=dict(t=88, b=60),
    )
    return fig


def build_closing_spread_section(df: pd.DataFrame) -> str:
    if go is None:
        return ""
    if not all(c in df.columns for c in REQUIRED_COLS):
        return """
  <section class="panel" aria-labelledby="piece6-heading">
    <h2 id="piece6-heading">6. Versus the closing line (optional)</h2>
    <p class="lede">Spread columns are not in the CSV yet. Run <code>python3 enrich_playoff_closing_spreads.py</code> once, then rebuild the dashboard.</p>
  </section>
"""

    b = _bye_divisional_subset(df)
    if b.empty:
        return ""

    mean_vs = float(b["closing_spread_margin_vs_expected"].mean())
    exp_mean = float(b["closing_spread_expected_margin_team"].mean())
    act_mean = float(b["closing_spread_actual_margin_team"].mean())
    beat_all = b["closing_spread_beat_expectation"].dropna()
    overall_rate = float((beat_all == 1).sum() / len(beat_all)) if len(beat_all) else float("nan")

    fig1 = _fig_margin_vs_market(b)
    fig2 = _fig_beat_rate(b)
    d1 = _fig_to_html(fig1, "chart_piece6_vs_line", False)
    d2 = _fig_to_html(fig2, "chart_piece6_beat", False)

    return f"""
  <section class="panel" aria-labelledby="piece6-heading">
    <h2 id="piece6-heading">6. A quiet check against the closing line</h2>
    <p class="lede">
      Bye teams are almost always <strong>favorites</strong> in their divisional opener, and betting markets bake that in before kickoff.
      These charts use the <strong>closing point spread</strong> from the nflverse schedule file (expected margin from each team’s side) and compare it to what actually happened.
      Think of it as one way to ask whether they looked <strong>flat</strong> relative to an outside benchmark—not a verdict on gambling, rust, or rest.
    </p>
    <div class="callout">
      <strong>In this slice of bye teams (divisional game 1):</strong> average expected margin from the line was about <strong>{exp_mean:+.1f}</strong> points,
      average actual margin was <strong>{act_mean:+.1f}</strong>, and the average gap (actual minus expected) was <strong>{mean_vs:+.1f}</strong> points.
      Roughly <strong>{100 * overall_rate:.0f}%</strong> of those games beat the closing number (pushes excluded from the rate).
    </div>
    <p class="note" style="margin-bottom:0.5rem;"><strong>How far above or below the number?</strong> Zero means right on the market’s expected margin; positive means they cleared it.</p>
    {d1}
    <p class="note" style="margin-top:0.75rem; margin-bottom:0.5rem;"><strong>Beat the closing expectation?</strong> Wins vs losses against the spread (pushes omitted from the denominator).</p>
    {d2}
    <p class="note">
      Lines summarize public money and bookmaker judgment—they are not ground truth. Use this section as a small piece of the rest-vs-rust puzzle, not the headline.
    </p>
  </section>
"""

