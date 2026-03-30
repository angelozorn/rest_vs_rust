#!/usr/bin/env python3
"""
Build rest_vs_rust_dashboard.html (static, hostable).
Run: python3 build_dashboard.py
Requires: pandas, plotly
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    import plotly.graph_objects as go
except ImportError as e:
    raise SystemExit("Install plotly: pip install plotly") from e

from dashboard_closing_spread_piece import build_closing_spread_section

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "playoff_data_injuries_added.csv"
OUT = ROOT / "rest_vs_rust_dashboard.html"

# Static copy for the top of the page (edit here if narrative or figures change).
EXECUTIVE_SUMMARY_HTML = """
<div class="executive-summary" role="region" aria-label="Executive summary">
  <p class="exec-title">Executive summary</p>
  <p class="exec-lede">
    This page explores the question: Does extra rest cause rust in NFL playoff outcomes?
    Using data from <strong>2002</strong> through <strong>2023</strong> to understand do
    bye weeks and/or sitting stars show up as rust in the playoffs, or does it mostly track
    better seeds and a shorter path to the Super Bowl? Below are summaries of each section of the analysis.
  </p>
  <ul class="exec-list">
    <li><strong>1. Super Bowl champions.</strong> Of <strong>22</strong> titles considered,
      <strong>13 (59.1%)</strong> went to teams with a <strong>first-round bye</strong> and
      <strong>9 (40.9%)</strong> to teams that played on Wild Card weekend.</li>
    <li><strong>2. Playoff-wide Super Bowl rates.</strong> Bye teams reached the Super Bowl in
      <strong>32 of 80</strong> tries (40.0%) and won it in <strong>13 of 80</strong> (16.2%).
      Wild Card teams were <strong>12/192</strong> (6.2%) making the championship game and
      <strong>9/192</strong> (4.7%) winning the Super Bowl. This gap is partly
      <em>bracket math</em> (an extra loss round). Teams surviving Wild Card weekend and still alive
      for divisional weekend were <strong>12/96</strong> (12.5%) to reach the Super Bowl versus
      <strong>32/80</strong> (40.0%) for bye teams. Bye teams make the Super Bowl at a higher rate.</li>
    <li><strong>3. Bye teams, divisional opener (“rust”).</strong> Splitting bye teams into
      <strong>double bye (rest starters final game of the season and have the bye)</strong> vs
      <strong>bye only</strong>, double bye teams went <strong>3-2</strong> (60% wins, <em>n = 5</em>)
      in the Divisional Round vs <strong>53-22</strong> (71%, <em>n = 75</em>) for bye only teams.
      The double-bye bucket is far too small to treat as a trend, but it has produced poor results so far.</li>
    <li><strong>4. Wild Card + roster rest flag.</strong> Teams that rested their starters in the last week
      of the season went <strong>13-11</strong> in Wild Card weekend (54.2%, <em>n = 24</em>); teams that
      didn’t went <strong>83-85</strong> (49.4%, <em>n = 168</em>) — this seems not to matter either way.</li>
    <li><strong>5. Wild Card + new injuries (no rest flag).</strong> This explores teams that didn’t rest
      their starters in the final week of the season and picked up new injuries in that final week. With
      <strong>new injury listings</strong> before the playoffs, teams went <strong>26-20</strong> (56.5%,
      <em>n = 46</em>) on wild-card weekend. Teams with <strong>no new injury listings</strong> went
      <strong>57-65</strong> (46.7%, <em>n = 122</em>). This indicates the tradeoff between resting players
      to limit injuries doesn’t indicate playoff success.</li>
    <li><strong>6. Versus the closing line.</strong> For <strong>80</strong> bye-team divisional openers
      with sportsbook spread data, the average gap versus the closing line’s implied margin was about
      <strong>-0.2</strong> points, and <strong>46%</strong> beat the spread. This would indicate a tiny bit of rust.</li>
  </ul>
  <div class="exec-conclusion">
    <strong>Bottom line.</strong> Bye teams face fewer playoff rounds and are higher seeds, meaning they play
    worse teams in the beginning of the playoffs. This shows up in Super Bowl trips and championships
    (sections 1–2) more clearly than any indicator that the rested teams are rusty. When you zoom into
    the first playoff games and betting lines (sections 3–6), the rest-vs-rust debate is inconclusive.
    Bye teams win their Divisional Round games 71% of the time, matching expectations. Next, non-bye teams
    that rest their players in the last week of the season don’t get a significant edge in their first playoff game.
    Once more, non-bye teams who don’t rest their players and add new injuries during the final regular season game
    actually do well in the Wild Card round. Lastly, bye-teams only cover the sportsbooks’ spread in the
    Divisional Round at 46%.
  </div>
</div>
"""


def load_df() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    df["bye"] = pd.to_numeric(df["bye"], errors="coerce").fillna(0).astype(int)
    df["reached_super_bowl"] = (
        df["deepest_round"].astype(str).str.strip().str.lower() == "superbowl"
    )
    losses = pd.to_numeric(df["playoff_losses"], errors="coerce").fillna(-1)
    df["won_super_bowl"] = df["reached_super_bowl"] & (losses == 0)
    wins = pd.to_numeric(df["playoff_wins"], errors="coerce").fillna(0).astype(int)
    # Still “in it” once divisional weekend starts: bye teams always; WC teams only if they won their opener.
    df["reached_divisional_window"] = (df["bye"] == 1) | ((df["bye"] == 0) & (wins >= 1))
    df["double_bye"] = pd.to_numeric(df.get("double_bye"), errors="coerce").fillna(0).astype(int)
    df["rested"] = pd.to_numeric(df.get("rested"), errors="coerce").fillna(0).astype(int)
    df["new_injury_count"] = pd.to_numeric(
        df.get("new_injury_count"), errors="coerce"
    ).fillna(0).astype(int)

    raw = df["first_playoff_score"].astype(str).str.strip()
    ex = raw.str.extract(r"^(\d+)\s*-\s*(\d+)$", expand=True)
    pf = pd.to_numeric(ex[0], errors="coerce")
    pa = pd.to_numeric(ex[1], errors="coerce")
    df["first_game_margin"] = pf - pa
    df["first_game_win"] = np.where(
        pf.notna() & pa.notna(), (pf > pa).astype(float), np.nan
    )
    df["has_first_game_score"] = df["first_game_margin"].notna()

    db = df["double_bye"].eq(1)
    b = df["bye"].eq(1)
    df["rest_group"] = np.select(
        [db, b],
        ["Double bye", "Bye only"],
        default="Wild Card path",
    )
    return df


def super_bowl_winner_bye_stats(df: pd.DataFrame) -> dict:
    """Counts for Super Bowl champions (zero playoff losses) with vs without first-round bye."""
    winners = df[df["won_super_bowl"]]
    n = len(winners)
    y0 = int(df["year_x"].min()) if len(df) else None
    y1 = int(df["year_x"].max()) if len(df) else None
    if n == 0:
        return {
            "n": 0,
            "n_bye": 0,
            "n_no_bye": 0,
            "pct_bye": 0.0,
            "pct_no": 0.0,
            "y0": y0,
            "y1": y1,
        }
    n_bye = int(winners["bye"].sum())
    n_no_bye = n - n_bye
    return {
        "n": n,
        "n_bye": n_bye,
        "n_no_bye": n_no_bye,
        "pct_bye": 100.0 * n_bye / n,
        "pct_no": 100.0 * n_no_bye / n,
        "y0": y0,
        "y1": y1,
    }


def fig_super_bowl_champions_bye(df: pd.DataFrame) -> go.Figure:
    """Bar chart: share of Super Bowl titles that went to bye vs non-bye teams."""
    winners = df[df["won_super_bowl"]]
    n = len(winners)
    if n == 0:
        fig = go.Figure()
        fig.update_layout(
            title="Super Bowl champions — first-round bye vs Wild Card path",
            annotations=[
                dict(
                    text="No Super Bowl winners in this dataset",
                    showarrow=False,
                    x=0.5,
                    y=0.5,
                    xref="paper",
                    yref="paper",
                    font=dict(size=14, color="#64748b"),
                )
            ],
            template="plotly_white",
            font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
            height=320,
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
        )
        return fig

    n_bye = int(winners["bye"].sum())
    n_no = n - n_bye
    labels = ["First-round bye", "No first-round bye (Wild Card path)"]
    pcts = [n_bye / n, n_no / n]
    texts = [
        f"{n_bye} of {n}<br>({100 * n_bye / n:.1f}%)",
        f"{n_no} of {n}<br>({100 * n_no / n:.1f}%)",
    ]
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=pcts,
            text=texts,
            textposition="outside",
            textfont=dict(size=11),
            marker_color=["#fbbf24", "#38bdf8"],
            hovertemplate="%{y:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Super Bowl champions: share with vs without a first-round bye",
        yaxis_title="Share of championships in this dataset",
        yaxis_tickformat=".0%",
        yaxis=dict(range=[0, 1.12]),
        xaxis_title="",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=440,
        margin=dict(t=100, b=72),
        showlegend=False,
    )
    return fig


def rates_by_bye(df: pd.DataFrame) -> dict:
    out = {}
    for label, mask in [("Had a first-round bye", df["bye"] == 1), ("Played Wild Card weekend", df["bye"] == 0)]:
        sub = df.loc[mask]
        n = len(sub)
        r_sb = sub["reached_super_bowl"].sum()
        w_sb = sub["won_super_bowl"].sum()
        out[label] = {
            "n": n,
            "reached_sb": int(r_sb),
            "won_sb": int(w_sb),
            "rate_reach": r_sb / n if n else 0.0,
            "rate_win": w_sb / n if n else 0.0,
        }
    return out


def rates_by_bye_divisional_cohort(df: pd.DataFrame) -> dict:
    """Same as rates_by_bye but only teams that made it to the divisional round ‘window’ (bye = all; non-bye = won WC)."""
    d = df[df["reached_divisional_window"]].copy()
    out = {}
    for label, mask in [
        ("Had a first-round bye", d["bye"] == 1),
        ("Won their Wild Card game", d["bye"] == 0),
    ]:
        sub = d.loc[mask]
        n = len(sub)
        r_sb = sub["reached_super_bowl"].sum()
        w_sb = sub["won_super_bowl"].sum()
        out[label] = {
            "n": n,
            "reached_sb": int(r_sb),
            "won_sb": int(w_sb),
            "rate_reach": r_sb / n if n else 0.0,
            "rate_win": w_sb / n if n else 0.0,
        }
    return out


def yearly_sb_bye_share(df: pd.DataFrame) -> pd.DataFrame:
    """Per season: among the two Super Bowl teams, what share had a bye (0, 0.5, or 1)."""
    sb = df[df["reached_super_bowl"]].copy()
    rows = []
    for year, g in sb.groupby("year_x"):
        if len(g) != 2:
            continue
        bye_count = int(g["bye"].sum())
        rows.append(
            {
                "year": int(year),
                "bye_teams_in_super_bowl": bye_count,
                "share_with_bye": bye_count / 2.0,
            }
        )
    return pd.DataFrame(rows).sort_values("year")


def fig_grouped_rates(rates: dict, title: str, yaxis_title: str) -> go.Figure:
    labels = list(rates.keys())
    reach = [rates[k]["rate_reach"] for k in labels]
    win = [rates[k]["rate_win"] for k in labels]
    text_reach = [
        f"{rates[k]['reached_sb']} of {rates[k]['n']} teams<br>({100 * rates[k]['rate_reach']:.1f}%)"
        for k in labels
    ]
    text_win = [
        f"{rates[k]['won_sb']} of {rates[k]['n']} teams<br>({100 * rates[k]['rate_win']:.1f}%)"
        for k in labels
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Reached the Super Bowl",
            x=labels,
            y=reach,
            marker_color="#38bdf8",
            text=text_reach,
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y:.1%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Won the Super Bowl",
            x=labels,
            y=win,
            marker_color="#fbbf24",
            text=text_win,
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        barmode="group",
        title=title,
        yaxis_title=yaxis_title,
        yaxis_tickformat=".0%",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0.5, xanchor="center"),
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=480,
        margin=dict(t=100, b=80),
    )
    return fig


def fig_history(yearly: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yearly["year"],
            y=yearly["share_with_bye"],
            mode="lines+markers",
            name="Share of Super Bowl teams that had a bye",
            line=dict(color="#0ea5e9", width=2),
            marker=dict(size=8),
            customdata=yearly["bye_teams_in_super_bowl"],
            hovertemplate="Season %{x}<br>%{y:.0%} had a first-round bye<br>(%{customdata} of 2 teams)<extra></extra>",
        )
    )
    fig.update_layout(
        title="Year by year: how many of the two Super Bowl teams had a first-round bye?",
        yaxis_title="Share of the two Super Bowl teams",
        yaxis_tickformat=".0%",
        yaxis=dict(range=[-0.05, 1.05], dtick=0.5),
        xaxis_title="Season",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=400,
        showlegend=False,
    )
    return fig


PIECE2_DIV_ORDER = ("Double bye", "Bye only")
PIECE2_COLORS = {
    "Double bye": "#16a34a",
    "Bye only": "#ea580c",
    "Wild Card path": "#2563eb",
}


def piece2_cohort(df: pd.DataFrame) -> pd.DataFrame:
    return df.loc[df["has_first_game_score"]].copy()


def wild_card_first_game_facts(g: pd.DataFrame) -> dict:
    wc = g.loc[g["rest_group"] == "Wild Card path"]
    valid = wc["first_game_win"].notna()
    w = int((wc.loc[valid, "first_game_win"] == 1).sum())
    l = int((wc.loc[valid, "first_game_win"] == 0).sum())
    return {
        "n": int(len(wc)),
        "wins": w,
        "losses": l,
        "mean_margin": float(wc["first_game_margin"].mean()) if len(wc) else float("nan"),
    }


def fig_first_game_margins_divisional(g: pd.DataFrame) -> go.Figure:
    """Only Double bye vs Bye only — both open in the divisional round (fair vs Wild Card pool)."""
    fig = go.Figure()
    for name in PIECE2_DIV_ORDER:
        y = g.loc[g["rest_group"] == name, "first_game_margin"].dropna()
        fig.add_trace(
            go.Box(
                y=y,
                name=name,
                marker_color=PIECE2_COLORS[name],
                boxmean=True,
                hovertemplate="%{y:.0f} pts<extra></extra>",
            )
        )
    fig.update_layout(
        title="Divisional round openers (bye teams) — scoring margin",
        yaxis_title="Points scored minus points allowed",
        xaxis_title="Bye type",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=440,
        showlegend=False,
        margin=dict(t=88, b=72),
    )
    ann = []
    for name in PIECE2_DIV_ORDER:
        n = (g["rest_group"] == name).sum()
        ann.append(
            dict(
                text=f"n = {n}",
                xref="x",
                yref="paper",
                x=name,
                y=1.05,
                showarrow=False,
                font=dict(size=11, color="#64748b"),
                xanchor="center",
            )
        )
    fig.update_layout(annotations=ann)
    return fig


def fig_first_game_win_rates_divisional(g: pd.DataFrame) -> go.Figure:
    labels = []
    rates = []
    texts = []
    for name in PIECE2_DIV_ORDER:
        sub = g.loc[g["rest_group"] == name]
        valid = sub["first_game_win"].notna()
        tot = int(valid.sum())
        w = int((sub.loc[valid, "first_game_win"] == 1).sum())
        labels.append(name)
        r = w / tot if tot else 0.0
        rates.append(r)
        texts.append(f"{w}-{tot - w}<br>(n={tot})")
    ymax = max(rates) if rates else 1.0
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=rates,
            marker_color=[PIECE2_COLORS[k] for k in labels],
            text=texts,
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y:.0%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Divisional round openers (bye teams) — who won game 1?",
        yaxis_title="Share of teams that won",
        yaxis_tickformat=".0%",
        yaxis=dict(range=[0, min(1.15, ymax * 1.3 + 0.08)]),
        xaxis_title="Bye type",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=400,
        margin=dict(t=88, b=72),
    )
    return fig


def fig_to_html(fig: go.Figure, div_id: str, include_plotlyjs: bool | str) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        div_id=div_id,
        config={"displayModeBar": True, "responsive": True},
    )


PIECE3_ORDER = ("Final-week rest pattern", "No rest pattern")
PIECE3_COLORS = {
    "Final-week rest pattern": "#059669",
    "No rest pattern": "#64748b",
}


def piece3_wild_card_rested_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """No bye, valid first-game score — first game is Wild Card weekend."""
    g = df.loc[df["has_first_game_score"] & (df["bye"] == 0)].copy()
    g["wc_rest_label"] = np.where(
        g["rested"].eq(1),
        "Final-week rest pattern",
        "No rest pattern",
    )
    return g


def fig_wc_rested_margins(g: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for name in PIECE3_ORDER:
        y = g.loc[g["wc_rest_label"] == name, "first_game_margin"].dropna()
        fig.add_trace(
            go.Box(
                y=y,
                name=name,
                marker_color=PIECE3_COLORS[name],
                boxmean=True,
                hovertemplate="%{y:.0f} pts<extra></extra>",
            )
        )
    fig.update_layout(
        title="Wild Card weekend (no bye) — scoring margin in game 1",
        yaxis_title="Points scored minus points allowed",
        xaxis_title="Roster activity before the playoffs",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=440,
        showlegend=False,
        margin=dict(t=88, b=72),
    )
    ann = []
    for name in PIECE3_ORDER:
        n = (g["wc_rest_label"] == name).sum()
        ann.append(
            dict(
                text=f"n = {n}",
                xref="x",
                yref="paper",
                x=name,
                y=1.05,
                showarrow=False,
                font=dict(size=11, color="#64748b"),
                xanchor="center",
            )
        )
    fig.update_layout(annotations=ann)
    return fig


def fig_wc_rested_win_rates(g: pd.DataFrame) -> go.Figure:
    labels = []
    rates = []
    texts = []
    for name in PIECE3_ORDER:
        sub = g.loc[g["wc_rest_label"] == name]
        valid = sub["first_game_win"].notna()
        tot = int(valid.sum())
        w = int((sub.loc[valid, "first_game_win"] == 1).sum())
        labels.append(name)
        r = w / tot if tot else 0.0
        rates.append(r)
        texts.append(f"{w}-{tot - w}<br>(n={tot})")
    ymax = max(rates) if rates else 1.0
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=rates,
            marker_color=[PIECE3_COLORS[k] for k in labels],
            text=texts,
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y:.0%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Wild Card weekend (no bye) — who won game 1?",
        yaxis_title="Share of teams that won",
        yaxis_tickformat=".0%",
        yaxis=dict(range=[0, min(1.15, ymax * 1.3 + 0.08)]),
        xaxis_title="Roster activity before the playoffs",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=400,
        margin=dict(t=88, b=72),
    )
    return fig


PIECE4_ORDER = (
    "New injury listings before playoffs",
    "No new injury listings",
)
PIECE4_COLORS = {
    "New injury listings before playoffs": "#dc2626",
    "No new injury listings": "#475569",
}


def piece4_wc_no_rest_injury_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """
    Wild Card path, no final-week rest flag, valid first-game score.
    Split on whether new_injury_count > 0 (new Out/Doubtful by first playoff report vs last reg game).
    """
    g = df.loc[
        df["has_first_game_score"] & (df["bye"] == 0) & (df["rested"] == 0)
    ].copy()
    g["wc_injury_label"] = np.where(
        g["new_injury_count"] > 0,
        "New injury listings before playoffs",
        "No new injury listings",
    )
    return g


def fig_wc_injury_margins(g: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for name in PIECE4_ORDER:
        y = g.loc[g["wc_injury_label"] == name, "first_game_margin"].dropna()
        fig.add_trace(
            go.Box(
                y=y,
                name=name,
                marker_color=PIECE4_COLORS[name],
                boxmean=True,
                hovertemplate="%{y:.0f} pts<extra></extra>",
            )
        )
    fig.update_layout(
        title="Wild Card game 1 — no rest flag, split by new injury listings",
        yaxis_title="Points scored minus points allowed",
        xaxis_title="Injury report change entering the playoffs",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=440,
        showlegend=False,
        margin=dict(t=88, b=88),
    )
    ann = []
    for name in PIECE4_ORDER:
        n = (g["wc_injury_label"] == name).sum()
        ann.append(
            dict(
                text=f"n = {n}",
                xref="x",
                yref="paper",
                x=name,
                y=1.05,
                showarrow=False,
                font=dict(size=11, color="#64748b"),
                xanchor="center",
            )
        )
    fig.update_layout(annotations=ann)
    return fig


def fig_wc_injury_win_rates(g: pd.DataFrame) -> go.Figure:
    labels = []
    rates = []
    texts = []
    for name in PIECE4_ORDER:
        sub = g.loc[g["wc_injury_label"] == name]
        valid = sub["first_game_win"].notna()
        tot = int(valid.sum())
        w = int((sub.loc[valid, "first_game_win"] == 1).sum())
        labels.append(name)
        r = w / tot if tot else 0.0
        rates.append(r)
        texts.append(f"{w}-{tot - w}<br>(n={tot})")
    ymax = max(rates) if rates else 1.0
    fig = go.Figure(
        go.Bar(
            x=labels,
            y=rates,
            marker_color=[PIECE4_COLORS[k] for k in labels],
            text=texts,
            textposition="outside",
            textfont=dict(size=11),
            hovertemplate="%{y:.0%}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Wild Card game 1 — who won? (no rest flag cohort)",
        yaxis_title="Share of teams that won",
        yaxis_tickformat=".0%",
        yaxis=dict(range=[0, min(1.15, ymax * 1.3 + 0.08)]),
        xaxis_title="Injury report change entering the playoffs",
        template="plotly_white",
        font=dict(family="system-ui, Segoe UI, sans-serif", size=14),
        height=400,
        margin=dict(t=88, b=88),
    )
    return fig


def format_wild_card_callout(facts: dict) -> str:
    mm = facts["mean_margin"]
    mm_s = f"{mm:.1f}" if mm == mm else "—"  # NaN check
    return f"""
    <div class="callout" style="background:#fef3c7;border-left-color:#d97706;color:#78350f;">
      <strong>Why Wild Card teams are not on the charts below:</strong>
      Every Wild Card game sends one team home happy and one home sad. In this dataset those teams went
      <strong>{facts["wins"]}-{facts["losses"]}</strong> in their first playoff game
      ({facts["n"]} team-seasons with a score)—exactly a .500 split by design.
      The average scoring margin for the whole group is <strong>{mm_s} points</strong>, i.e. the wins and losses cancel out.
      Putting that bar next to bye teams would look like a “finding,” but it is mostly <em>bracket arithmetic</em>, not rust or rest.
    </div>
    """


def build_page(
    sb_stats: dict,
    fig_sb_champs: go.Figure,
    fig1: go.Figure,
    fig1b: go.Figure,
    fig2: go.Figure,
    fig_p2_margin: go.Figure,
    fig_p2_win: go.Figure,
    piece2_wc_callout: str,
    fig_p3_margin: go.Figure,
    fig_p3_win: go.Figure,
    fig_p4_margin: go.Figure,
    fig_p4_win: go.Figure,
    piece6_section: str,
) -> str:
    d_sb = fig_to_html(fig_sb_champs, "chart_piece_sb_champs_bye", "cdn")
    d1 = fig_to_html(fig1, "chart_piece1_rates", False)
    d1b = fig_to_html(fig1b, "chart_piece1_rates_normalized", False)
    d2 = fig_to_html(fig2, "chart_piece1_history", False)
    dp2a = fig_to_html(fig_p2_margin, "chart_piece2_margin", False)
    dp2b = fig_to_html(fig_p2_win, "chart_piece2_win", False)
    dp3a = fig_to_html(fig_p3_margin, "chart_piece3_margin", False)
    dp3b = fig_to_html(fig_p3_win, "chart_piece3_win", False)
    dp4a = fig_to_html(fig_p4_margin, "chart_piece4_margin", False)
    dp4b = fig_to_html(fig_p4_win, "chart_piece4_win", False)

    n_sb = int(sb_stats["n"])
    if n_sb == 0:
        sb_callout = """<div class="callout">
      <strong>No champions in file:</strong> There are no rows that qualify as Super Bowl winners (zero playoff losses).
      Check <code>playoff_data_injuries_added.csv</code> or rerun the merge pipeline.
    </div>"""
    else:
        y0, y1 = sb_stats["y0"], sb_stats["y1"]
        nb, nn = int(sb_stats["n_bye"]), int(sb_stats["n_no_bye"])
        pb, pn = sb_stats["pct_bye"], sb_stats["pct_no"]
        sb_callout = f"""<div class="callout">
      <strong>Quick count:</strong> From <strong>{y0}</strong> through <strong>{y1}</strong>,
      the dataset lists <strong>{n_sb}</strong> Super Bowl champions. Of those titles,
      <strong>{nb} ({pb:.1f}%)</strong> went to teams that <strong>had a first-round bye</strong>, and
      <strong>{nn} ({pn:.1f}%)</strong> to teams that <strong>did not</strong>.
    </div>"""

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Rest vs rust — dashboard</title>
  <style>
    body {{
      font-family: system-ui, "Segoe UI", sans-serif;
      line-height: 1.6;
      color: #1e293b;
      max-width: 920px;
      margin: 0 auto;
      padding: 1.5rem 1rem 3rem;
      background: #f8fafc;
    }}
    h1 {{ font-size: 1.75rem; margin-bottom: 0.35rem; }}
    .executive-summary {{
      background: #fff;
      border-radius: 12px;
      padding: 1.25rem 1.5rem 1.5rem;
      box-shadow: 0 1px 3px rgba(0,0,0,0.08);
      margin-bottom: 2rem;
      border-top: 4px solid #0ea5e9;
      max-width: 100%;
    }}
    .exec-title {{
      font-size: 1.05rem;
      font-weight: 700;
      color: #0f172a;
      margin: 0 0 0.85rem;
      letter-spacing: 0.04em;
      text-transform: uppercase;
    }}
    .exec-lede {{
      margin: 0 0 1rem;
      color: #475569;
      max-width: 72ch;
      font-size: 0.98rem;
    }}
    .exec-list {{
      margin: 0.5rem 0 1rem 1.2rem;
      padding: 0;
      color: #334155;
      max-width: 72ch;
      font-size: 0.95rem;
    }}
    .exec-list li {{ margin-bottom: 0.6rem; }}
    .exec-list li strong {{ color: #0f172a; }}
    .exec-conclusion {{
      margin: 1.2rem 0 0;
      padding: 1rem 1.15rem;
      background: #f1f5f9;
      border-radius: 8px;
      color: #0f172a;
      font-size: 0.98rem;
      max-width: 72ch;
      line-height: 1.55;
    }}
    section.panel {{
      background: #fff;
      border-radius: 12px;
      padding: 1.25rem 1.5rem 2rem;
      box-shadow: 0 1px 3px rgba(0,0,0,0.08);
      margin-bottom: 2rem;
    }}
    h2 {{ font-size: 1.2rem; color: #0f172a; margin-top: 0; }}
    .lede {{ color: #475569; margin-bottom: 1rem; max-width: 65ch; }}
    .note {{ font-size: 0.9rem; color: #64748b; margin-top: 1rem; max-width: 65ch; }}
    .callout {{
      background: #e0f2fe;
      border-left: 4px solid #0284c7;
      padding: 1rem 1.25rem;
      border-radius: 0 8px 8px 0;
      margin: 1rem 0 1.25rem;
      max-width: 70ch;
      color: #0c4a6e;
      font-size: 0.95rem;
    }}
    footer {{ font-size: 0.8rem; color: #94a3b8; margin-top: 2rem; }}
  </style>
</head>
<body>
  <h1>Rest vs rust in the NFL playoffs</h1>
  {EXECUTIVE_SUMMARY_HTML}

  <section class="panel" aria-labelledby="piece-sb-champs-heading">
    <h2 id="piece-sb-champs-heading">1. Super Bowl champions — first-round bye or not</h2>
    <p class="lede">
      This section looks only at teams that <strong>won the Super Bowl</strong> in a given season: they reached the Super Bowl
      and have <strong>zero playoff losses</strong> (the same winner definition as in section 2). The chart splits those
      championships by whether the champ <strong>skipped Wild Card weekend</strong> with a first-round bye or
      <strong>played on Wild Card weekend</strong> first.
    </p>
    {sb_callout}
    {d_sb}
    <p class="note">
      <strong>How to read it:</strong> Each bar is a share of <em>titles</em> in the file, not of all playoff teams.
      “First-round bye” means their first listed playoff game was the divisional round—the same coding used elsewhere on this page.
    </p>
  </section>

  <section class="panel" aria-labelledby="piece1-heading">
    <h2 id="piece1-heading">2. Super Bowl appearances and wins</h2>
    <p class="lede">
      Teams with a <strong>first-round bye</strong> skip Wild Card weekend and start in the divisional round.
      Everyone else plays an extra game to get there. The charts compare how often each side
      <strong>reached the Super Bowl</strong> and how often they <strong>won it</strong>—using every playoff team
      in this dataset (one row per team per season they made the playoffs).
    </p>
    <div class="callout">
      <strong>Why the first chart tilts against Wild Card teams:</strong>
      Wild Card weekend is an extra round of single-elimination games. A big chunk of those teams lose immediately and
      never get a chance at the later rounds—so their Super Bowl odds are <em>mechanically</em> lower before talent
      even enters the story. Bye teams never face that cut. The <strong>second bar chart</strong> tries to level the playing field
      by counting only teams that were still alive once divisional weekend starts (every bye team, plus Wild Card teams
      that won their first game).
    </div>
    <p class="note" style="margin-bottom:0.5rem;"><strong>Chart A — everyone who made the playoffs</strong> (raw comparison).</p>
    {d1}
    <p class="note">
      <strong>How to read the bars:</strong> Blue = made it to the Super Bowl that season. Gold = won the Super Bowl.
      Labels show counts (for example “6 of 80 teams”). Bye teams are usually the top seeds, so a higher bar is not
      proof the bye caused anything—it is just what happened in these years.
    </p>
    <p class="note" style="margin-bottom:0.5rem;"><strong>Chart B — same metrics, but only teams that reached the divisional “window”</strong>
      (bye teams in full vs Wild Card teams that won their opener).</p>
    {d1b}
    <p class="note">
      This removes teams that were knocked out on Wild Card weekend, so you are not mixing “never got a second game”
      with “had a shorter path from the start.” It is still not a perfect apples-to-apples test—opponents and seeding differ—but
      it addresses the extra-loss round you called out.
    </p>
    {d2}
    <p class="note">
      <strong>Year-by-year line:</strong> Each season has exactly two Super Bowl teams. This line shows what fraction
      of those two spots went to bye teams (0%, 50%, or 100% for a given year). It is a simple way to see
      whether bye teams were common in the big game in a given season.
    </p>
    <p class="note">
      <strong>Winner vs loser:</strong> A team counts as winning the Super Bowl here only if they have zero playoff losses
      that year—i.e. they won every postseason game they played (same definition as section 1).
    </p>
  </section>

  <section class="panel" aria-labelledby="piece2-heading">
    <h2 id="piece2-heading">3. First playoff game — the “rust” check for bye teams</h2>
    <p class="lede">
      Bye teams sit out Wild Card weekend, so their <strong>first</strong> postseason game is the <strong>divisional</strong> round—the natural place to look for rust.
      We split those teams into <strong>double bye</strong> (bye plus your roster-rest pattern in the data) and <strong>bye only</strong>.
      Wild Card teams are discussed in the yellow box: pooling <em>all</em> of them in the same bar chart as bye teams is misleading for reasons that are mostly math, not football.
    </p>
    <div class="callout">
      <strong>Heads up:</strong> Only <strong>five</strong> team-seasons in this file carry the “double bye” flag—treat that group as a highlight reel, not a trend line.
      Scores come from <code>first_playoff_score</code> as <em>their points minus the opponent’s</em> in that first playoff game.
    </div>
    {piece2_wc_callout}
    <p class="note" style="margin-bottom:0.5rem;"><strong>Charts — divisional openers only</strong> (double bye vs bye only). Positive margin = they outscored the opponent that day.</p>
    {dp2a}
    <p class="note" style="margin-top:0.75rem; margin-bottom:0.5rem;"><strong>Who won that divisional opener?</strong></p>
    {dp2b}
    <p class="note">
      Opponent strength, home field, and injuries still drive most of the spread. This section is meant to show <em>where</em> rust would appear in the schedule,
      not to prove a single narrative.
    </p>
  </section>

  <section class="panel" aria-labelledby="piece3-heading">
    <h2 id="piece3-heading">4. No bye, but key players rested — Wild Card opener</h2>
    <p class="lede">
      Some playoff teams <strong>do not</strong> earn a first-round bye but still show your pipeline’s
      <strong>roster “rest” pattern</strong> in the late regular season (key players sitting, then returning before the playoffs).
      Their first postseason game is still <strong>Wild Card weekend</strong>. The charts compare those teams to other Wild Card–path
      teams that <strong>do not</strong> carry that rest flag—same round, different late-season story.
    </p>
    <div class="callout">
      <strong>What “rest” means here:</strong> It is the binary <code>rested</code> field in your data (derived from weekly roster statuses),
      not the coach’s press conference. Only <strong>24</strong> no-bye playoff team-seasons in this file are flagged—interesting, but not a huge sample.
      Unlike lumping <em>all</em> Wild Card teams into one bar, splitting into two subgroups can move off a 50-50 split; the two bars still belong to the same overall pool of games, so read them as exploratory.
    </div>
    <p class="note" style="margin-bottom:0.5rem;"><strong>Scoring margin</strong> in their first playoff game (Wild Card).</p>
    {dp3a}
    <p class="note" style="margin-top:0.75rem; margin-bottom:0.5rem;"><strong>Share that won</strong> that Wild Card game.</p>
    {dp3b}
    <p class="note">
      Matchups and home field still dominate single games. If rested teams look better or worse here, treat it as a prompt for a deeper story—not a final answer.
    </p>
  </section>

  <section class="panel" aria-labelledby="piece4-heading">
    <h2 id="piece4-heading">5. Played starters late, then new injuries showed up — Wild Card weekend</h2>
    <p class="lede">
      This slice keeps only teams that <strong>did not</strong> carry the final-week roster-rest flag (<code>rested = 0</code>),
      so we are looking at clubs that (per your data) were not sitting stars in that “rest window” before the playoffs.
      We then split them on <code>new_injury_count</code>: players who were <strong>not</strong> listed Out/Doubtful after the last regular-season game
      but <strong>were</strong> by the first playoff game—a practical stand-in for “new bad injury news heading into the postseason,”
      often tied to that last regular-season outing. Everyone here still starts on the <strong>Wild Card</strong> path (no bye).
    </p>
    <div class="callout">
      <strong>What the count is not:</strong> It does not diagnose how someone got hurt; it only compares two official-style injury snapshots in your pipeline.
      Teams with <code>new_injury_count = 0</code> simply had no new Out/Doubtful names by that definition—not guaranteed “healthy,” just no new listings in that gap.
    </div>
    <p class="note" style="margin-bottom:0.5rem;"><strong>Scoring margin</strong> in the Wild Card opener.</p>
    {dp4a}
    <p class="note" style="margin-top:0.75rem; margin-bottom:0.5rem;"><strong>Share that won</strong> that Wild Card game.</p>
    {dp4b}
    <p class="note">
      These two groups are both subsets of the same Wild Card pool (with the rest flag filtered out), so the win-rate bars can diverge from 50-50 without breaking the bracket logic from section 2—but strength of schedule and small samples still matter.
    </p>
  </section>
{piece6_section}
  <footer>
    Built from <code>playoff_data_injuries_added.csv</code> · Regenerate with <code>python3 build_dashboard.py</code>
  </footer>
</body>
</html>
"""


def main() -> None:
    if not DATA.exists():
        raise SystemExit(f"Missing {DATA}")
    df = load_df()
    rates_all = rates_by_bye(df)
    rates_div = rates_by_bye_divisional_cohort(df)
    yearly = yearly_sb_bye_share(df)
    fig_a = fig_grouped_rates(
        rates_all,
        "Chart A — All playoff teams: Super Bowl trips and titles",
        "Share of all playoff teams in the data",
    )
    fig_b = fig_grouped_rates(
        rates_div,
        "Chart B — Teams still in once divisional weekend starts",
        "Share of teams in this narrower group",
    )
    g2 = piece2_cohort(df)
    wc_callout = format_wild_card_callout(wild_card_first_game_facts(g2))
    g2_div = g2[g2["rest_group"].isin(PIECE2_DIV_ORDER)]
    fig_p2_m = fig_first_game_margins_divisional(g2_div)
    fig_p2_w = fig_first_game_win_rates_divisional(g2_div)
    g3 = piece3_wild_card_rested_cohort(df)
    fig_p3_m = fig_wc_rested_margins(g3)
    fig_p3_w = fig_wc_rested_win_rates(g3)
    g4 = piece4_wc_no_rest_injury_cohort(df)
    fig_p4_m = fig_wc_injury_margins(g4)
    fig_p4_w = fig_wc_injury_win_rates(g4)
    piece6 = build_closing_spread_section(df)
    sb_stats = super_bowl_winner_bye_stats(df)
    fig_sb = fig_super_bowl_champions_bye(df)
    html = build_page(
        sb_stats,
        fig_sb,
        fig_a,
        fig_b,
        fig_history(yearly),
        fig_p2_m,
        fig_p2_w,
        wc_callout,
        fig_p3_m,
        fig_p3_w,
        fig_p4_m,
        fig_p4_w,
        piece6,
    )
    OUT.write_text(html, encoding="utf-8")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
