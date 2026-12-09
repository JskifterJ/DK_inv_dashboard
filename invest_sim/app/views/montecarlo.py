"""Monte Carlo: the simulator's plan under random returns and sampled macro regimes."""

from __future__ import annotations

from dataclasses import replace

import streamlit as st

from invest_sim.app import charts
from invest_sim.app.profile import Profile
from invest_sim.app.widgets import fmt_compact, money_input
from invest_sim.core.engine import simulate, summarise_monte_carlo
from invest_sim.core.regimes import load_regimes


@st.cache_data(show_spinner=False)
def _hist_vol(ticker: str) -> tuple[float, str]:
    from invest_sim.data.prices import PriceStore, summary_stats

    df = PriceStore().history(ticker)
    return (summary_stats(df)["volatility"], df.attrs.get("source", "")) if not df.empty else (float("nan"), "")


def render(profile: Profile, ctx: dict) -> None:
    cur = ctx["currency"]
    st.header("Monte Carlo")
    st.caption(
        "Same plan as the Simulator tab. Each path draws a macro regime, then a yearly equity shock "
        "shared by all equity accounts and a smaller bond shock. All paths run as one vectorised NumPy loop."
    )

    ref = "EUNL.DE" if profile.country == "DK" else "CHSPI.SW"
    vol_hist, src = _hist_vol(ref)
    a, b, c, d = st.columns(4)
    sims = a.slider("Paths", 100, 10_000, 2_000, 100)
    vol = b.slider("Equity volatility (% a year)", 2.0, 30.0, 15.0, 0.5) / 100
    if vol_hist == vol_hist:
        b.caption(f"{ref}, monthly data ({src}): {vol_hist:.1%}")
    seed = c.number_input("Seed", 0, 1_000_000, 42)
    with d:
        target = money_input(f"Target net worth ({cur})", f"{profile.country}_target", ctx["target"], 0, 1e9, 100_000)

    regimes = load_regimes()
    cols = st.columns(len(regimes))
    defaults = {"Base": 55, "Bull": 25, "Bear": 20}
    probs = {name: cols[i].slider(f"P({name}) %", 0, 100, defaults.get(name, 0)) for i, name in enumerate(regimes)}

    market = replace(ctx["market"], volatility=vol)
    res = simulate(ctx["household"], ctx["plan"], market, profile.tax, regimes, probs, n_paths=sims, seed=int(seed))
    s = summarise_monte_carlo(res, target)
    m = st.columns(5)
    m[0].metric("P(reach target)", f"{s.prob_hit_target:.1%}")
    m[1].metric(f"P5 ({cur})", fmt_compact(s.p5))
    m[2].metric(f"Median ({cur})", fmt_compact(s.p50))
    m[3].metric(f"P95 ({cur})", fmt_compact(s.p95))
    m[4].metric("Years with negative cash flow", f"{s.mean_shortfall_years:.1f}", help="Average per path")
    st.plotly_chart(charts.fan(s.fan, f"Net worth across {sims:,} paths ({cur})", cur, target), width="stretch")
    st.plotly_chart(
        charts.histogram(res.final("Net Worth"), f"Final net worth, year {res.years}", cur, target),
        width="stretch",
    )
    st.caption("Sampled regime mix: " + ", ".join(f"{k} {v:.0%}" for k, v in s.regime_share.items()))
