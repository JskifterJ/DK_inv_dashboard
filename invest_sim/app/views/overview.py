"""Overview: what the profile implies today (tax, reserve, where current cash should go)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from invest_sim.app import charts
from invest_sim.app.profile import Profile
from invest_sim.app.widgets import fmt_money, fmt_pct, money_input
from invest_sim.core.planning import holding_fit_score
from invest_sim.tax.base import LabourInput
from invest_sim.tax.ch import PROFESSIONAL_TRADER_NOTE, WITHHOLDING_NOTE, SwissTax
from invest_sim.tax.dk import DanishTax


def _labour(profile: Profile, pretax_override: float | None = None):
    h, tax = profile.household, profile.tax
    wage = np.array([h.gross_income])
    planned = tax.planned_contributions(h, wage, tax.new_state(1))
    pretax = sum(planned.values(), np.zeros(1)) if pretax_override is None else np.array([pretax_override])
    return tax.labour_tax(LabourInput(h, wage, np.zeros(1), pretax, np.zeros(1))), planned


def render(profile: Profile) -> None:
    h, tax, cur = profile.household, profile.tax, profile.currency
    st.header("Overview")
    st.caption("What the profile in the sidebar implies today, before any projection.")

    lt, planned = _labour(profile)
    pretax = float(sum(v[0] for v in planned.values()))
    eff = float(lt.total[0] / h.gross_income) if h.gross_income else 0.0
    spend = profile.defaults["living"] + profile.defaults["fixed"] + profile.defaults["car"]
    reserve_target = spend / 12 * h.reserve_months
    investable = max(0.0, h.cash - reserve_target)
    room = sum(profile.cap_room.values())
    top_up = min(room, investable)

    c = st.columns(4)
    c[0].metric("Tax + social on wages", fmt_pct(eff), help="Income tax and social contributions / gross wages")
    c[1].metric("Marginal rate on investment income", fmt_pct(tax.marginal_income_rate(h)))
    c[2].metric("Reserve target", fmt_money(reserve_target, cur), f"{h.reserve_months} months", delta_color="off")
    c[3].metric("Investable cash now", fmt_money(investable, cur))

    left, right = st.columns(2)
    with left:
        items = {k: float(v[0]) for k, v in lt.breakdown.items() if abs(float(v[0])) > 0.5}
        if pretax:
            items["Pre-tax pension contributions"] = pretax
        net = h.gross_income - float(lt.total[0]) - pretax
        st.plotly_chart(
            charts.hbar([*items, "Net pay"], [*items.values(), net], f"Where gross wages go, year 1 ({cur})", cur),
            width="stretch",
        )
    with right:
        st.plotly_chart(
            charts.hbar(
                ["Liquid reserve", "Capped account top-up", "Invest elsewhere"],
                [min(h.cash, reserve_target), top_up, investable - top_up],
                f"Routing of current cash ({cur})",
                cur,
            ),
            width="stretch",
        )
        st.caption("Current cash only, in priority order. Projections are in the Simulator tab.")

    if isinstance(tax, DanishTax):
        _denmark(profile, investable - top_up, room)
    elif isinstance(tax, SwissTax):
        _switzerland(profile, lt, pretax)


# ── Denmark ──────────────────────────────────────────────────────────────
def _denmark(profile: Profile, outside_ask: float, ask_room: float) -> None:
    tax: DanishTax = profile.tax
    h, cur = profile.household, profile.currency
    p = tax.p
    st.subheader("Account structure outside ASK")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Structure": "Private accounts",
                    "When": "Simplicity, direct ownership",
                    "Tax": "27/42 % share income",
                },
                {
                    "Structure": "Holding ApS",
                    "When": "Large capital, long reinvestment horizon",
                    "Tax": f"{p.corporate.rate:.0%} corporate + admin, dividend tax on extraction",
                },
                {"Structure": "Hybrid", "When": "Flexibility between private and company", "Tax": "Combination"},
            ]
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(f"Selected in the sidebar: **{profile.architecture}**")

    with st.expander("Holding ApS: deferral, succession and a break-even calculator"):
        st.markdown(
            "- **Deferral.** Returns stay in the company after 22 % corporate tax; private dividend tax is due only on extraction.\n"
            "- **Succession.** Shares can be transferred gradually to the next generation (needs legal and tax advice).\n"
            "- **Unlisted investments.** A company is often the natural vehicle for illiquid or unlisted positions.\n"
            "- **Trade-offs.** Yearly admin and compliance cost; two layers of tax on extraction; needs governance."
        )
        st.dataframe(
            pd.DataFrame(
                {
                    "Step": ["1 Structure", "2 Valuation", "3 Staged transfer", "4 Governance", "5 Dividend policy"],
                    "What happens": [
                        "Family wealth is pooled in a holding company instead of scattered private accounts.",
                        "Shares are valued on a documented basis, usually with an adviser.",
                        "Shares are gifted or sold gradually over several years.",
                        "A shareholder agreement sets votes, roles and dispute resolution.",
                        "The family decides when to distribute and when to reinvest.",
                    ],
                }
            ),
            hide_index=True,
            width="stretch",
        )

        k = st.columns(4)
        start = k[0].number_input(f"Start capital ({cur})", 100_000, 100_000_000, 2_000_000, 100_000)
        years = k[1].slider("Horizon (years)", 5, 40, 15, key="hold_years")
        r = k[2].slider("Gross return (% a year)", 2.0, 15.0, 8.0, 0.25, key="hold_r") / 100
        priv_rate = k[3].slider("Private tax on returns (%)", 10.0, 55.0, p.share_income.high_rate * 100, 0.5) / 100
        yrs = np.arange(0, years + 1)
        company = start * (1 + r * (1 - p.corporate.rate)) ** yrs
        private = start * (1 + r * (1 - priv_rate)) ** yrs
        company_after = company[-1] * (1 - priv_rate)
        m = st.columns(3)
        m[0].metric("Company route, distributed at the end", fmt_money(company_after, cur))
        m[1].metric("Private route, taxed yearly", fmt_money(private[-1], cur))
        m[2].metric("Difference", fmt_money(company_after - private[-1], cur))
        df = pd.DataFrame({"Year": yrs, "Company (before extraction)": company, "Private (after tax)": private})
        st.plotly_chart(
            charts.lines(
                df,
                "Year",
                {
                    "Company (before extraction)": "Company, before extraction",
                    "Private (after tax)": "Private, taxed yearly",
                },
                "Company vs private compounding",
                cur,
            ),
            width="stretch",
        )
        be = tax.holding_breakeven(max(outside_ask, 100_000), r)
        st.caption(
            f"Break-even portfolio for the {tax.holding_admin_cost:,.0f} {cur} admin cost at {r:.1%} return: "
            f"{be['breakeven_portfolio']:,.0f} {cur} (top-bracket private tax vs corporate tax). Admin cost is ignored in the chart."
        )

        t = st.columns(2)
        unlisted = t[0].toggle("Plan to invest in unlisted shares through a company", value=False)
        succession = t[1].toggle("Want gradual family succession", value=False)
        score, factors = holding_fit_score(
            outside_ask, h.gross_income, ask_room <= 0, profile.architecture, unlisted, succession
        )
        label = "High" if score >= 70 else "Medium" if score >= 40 else "Low"
        st.metric("Holding relevance score", f"{score}/100", label)
        st.dataframe(pd.DataFrame({"Contribution": factors}), hide_index=True, width="stretch")


# ── Switzerland ──────────────────────────────────────────────────────────
def _switzerland(profile: Profile, lt, pretax: float) -> None:
    tax: SwissTax = profile.tax
    h, cur = profile.household, profile.currency
    st.subheader("Pillar 3a and pillar-2 buy-in: tax effect this year")
    without, _ = _labour(profile, pretax_override=h.gross_income * tax.bvg_employee_rate)
    saving = float(without.income_tax[0] - lt.income_tax[0])
    voluntary = pretax - h.gross_income * tax.bvg_employee_rate
    c = st.columns(3)
    c[0].metric("Voluntary pre-tax contributions", fmt_money(voluntary, cur), "3a + buy-in")
    c[1].metric("Income tax saved this year", fmt_money(saving, cur))
    c[2].metric("Saving per franc contributed", fmt_pct(saving / voluntary) if voluntary > 0 else "n/a")
    st.caption(
        "Saving = income tax without the voluntary contributions minus income tax with them. "
        "Buy-ins cannot be withdrawn as a lump sum for three years (Art. 79b al. 3 BVG)."
    )

    st.subheader("Lump-sum tax on withdrawal")
    amounts = [50_000, 100_000, 250_000, 500_000, 1_000_000]
    custom = money_input(f"Other amount ({cur})", "ch_lump", 300_000, 0, 10_000_000, 10_000)
    rows = []
    for a in [*amounts, custom]:
        parts = tax.lump_sum_tax(np.array([a]), h)
        total = sum(float(v[0]) for v in parts.values())
        rows.append(
            {
                "Withdrawal": f"{a:,.0f}",
                **{k: f"{float(v[0]):,.0f}" for k, v in parts.items()},
                "Total": f"{total:,.0f}",
                "Rate": fmt_pct(total / a if a else 0, 2),
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    st.caption(
        "Taxed separately from other income at 1/5 of the scale rates. Withdrawals in the same year are added "
        "together, so spreading 3a accounts over several years lowers the rate (not modelled)."
    )

    with st.expander("Dividends, the 35 % withholding tax, and capital gains"):
        st.markdown(WITHHOLDING_NOTE)
        st.markdown(PROFESSIONAL_TRADER_NOTE)
