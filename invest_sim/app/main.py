"""Streamlit entry point. Run from the repo root: `streamlit run app.py`."""

from __future__ import annotations

import streamlit as st

from invest_sim.app.profile import render_sidebar
from invest_sim.app.views import assumptions, montecarlo, overview, portfolio, simulator

DISCLAIMER = (
    "Educational decision tool, not tax, legal or investment advice. Tax rules are simplified; "
    "individual circumstances change results. Consult a qualified adviser before acting."
)


def main() -> None:
    st.set_page_config(page_title="Household investment simulator", layout="wide", initial_sidebar_state="expanded")
    profile = render_sidebar()
    st.title(f"Household investment simulator: {'Denmark' if profile.country == 'DK' else 'Switzerland (Vaud)'}")
    st.caption(f"Tax year {profile.tax.year} · amounts in {profile.currency} · {DISCLAIMER}")

    tabs = st.tabs(["Overview", "Simulator", "Monte Carlo", "Portfolio", "Assumptions"])
    with tabs[0]:
        overview.render(profile)
    with tabs[1]:
        ctx = simulator.render(profile)
    with tabs[2]:
        montecarlo.render(profile, ctx)
    with tabs[3]:
        portfolio.render(profile)
    with tabs[4]:
        assumptions.render(profile)


if __name__ == "__main__":
    main()
