"""Sidebar: the household profile for each country, turned into a tax system and a Household.

Defaults describe fictional example households, not real people.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import streamlit as st

from invest_sim.app.widgets import money_input, pct_slider
from invest_sim.core.models import Household
from invest_sim.tax.base import TaxSystem
from invest_sim.tax.ch import SwissTax
from invest_sim.tax.dk import DanishTax
from invest_sim.tax.params import load_ch, load_dk

DK_CITIES = {
    "Copenhagen": {
        "municipal": 0.2480,
        "living": 32_000,
        "property_tax": 0.0092,
        "maintenance": 0.010,
        "car": 55_000,
        "rate": 0.045,
    },
    "Aarhus": {
        "municipal": 0.2460,
        "living": 28_000,
        "property_tax": 0.0086,
        "maintenance": 0.009,
        "car": 45_000,
        "rate": 0.043,
    },
    "Other municipality": {
        "municipal": 0.2400,
        "living": 24_000,
        "property_tax": 0.0078,
        "maintenance": 0.008,
        "car": 38_000,
        "rate": 0.041,
    },
}
# Monthly living costs are illustrative placeholders; property tax per mille from the Vaud communal table.
CH_LIVING = {"Pully": 7_000, "Lausanne": 6_500}


@dataclass
class Profile:
    country: str
    tax: TaxSystem
    household: Household
    currency: str
    place: str
    defaults: dict
    architecture: str = "Private accounts"
    cap_room: dict[str, float] = field(default_factory=dict)
    extras: dict = field(default_factory=dict)


def denmark_sidebar() -> Profile:
    p = load_dk()
    st.subheader("Household")
    city = st.selectbox("Municipality profile", list(DK_CITIES), index=0)
    c = DK_CITIES[city]
    married = st.toggle("Married / cohabiting", value=True, help="Doubles the share-income threshold and the ASK cap.")
    earners = st.radio("Earners", [1, 2], index=1, horizontal=True) if married else 1
    income = money_input("Gross household income (DKK/yr)", "dk_income", 1_200_000, 0, 20_000_000, 25_000)
    cash = money_input("Liquid cash (DKK)", "dk_cash", 600_000, 0, 50_000_000, 10_000)
    reserve_months = st.slider("Cash reserve (months of spending)", 3, 24, 9, key="dk_reserve")

    st.subheader("ASK and account structure")
    ask_cap = p.ask.deposit_cap * (2 if married else 1)
    if st.toggle("ASK already full", value=False):
        ask_funded = ask_cap
    else:
        ask_funded = money_input("ASK deposits so far (DKK)", "dk_ask_funded", 0, 0, ask_cap, 5_000)
    architecture = st.selectbox("Structure outside ASK", ["Private accounts", "Holding ApS", "Hybrid"])
    holding_admin = st.slider(
        "Holding ApS admin cost (DKK/yr)", 5_000, 50_000, int(p.corporate.holding_admin_cost), 1_000
    )

    with st.expander("Tax fine-tuning"):
        municipal = pct_slider("Municipal tax rate (%)", 22.0, 27.0, round(c["municipal"] * 100, 2), 0.01)
        adjust = pct_slider(
            "Adjustment to income tax (pp)",
            -8.0,
            8.0,
            0.0,
            0.5,
            help="For deductions the model omits (employment allowance, church tax, pension).",
        )
        pension_tax = pct_slider("Tax on pension income (%)", 15.0, 60.0, 37.0, 0.5)

    tax = DanishTax(
        p,
        municipal_rate=municipal,
        pension_tax_rate=pension_tax,
        income_tax_adjustment=adjust,
        holding_admin_cost=holding_admin,
        married=married,
    )
    h = Household(
        gross_income=income,
        living_cost=c["living"] * 12,
        cash=cash,
        reserve_months=reserve_months,
        married=married,
        earners=earners,
        starting_balances={"ask": ask_funded},
        cap_used={"ask": ask_funded},
    )
    return Profile(
        "DK",
        tax,
        h,
        "DKK",
        city,
        {
            "living": c["living"] * 12,
            "fixed": 120_000,
            "car": c["car"],
            "home": 4_500_000,
            "property_tax": c["property_tax"],
            "maintenance": c["maintenance"],
            "mortgage_rate": c["rate"],
            "target": 15_000_000,
            "public_pension": 180_000,
            "private_pension": 120_000,
        },
        architecture=architecture,
        cap_room={"ask": max(0.0, ask_cap - ask_funded)},
        extras={"ask_cap": ask_cap, "ask_funded": ask_funded},
    )


def switzerland_sidebar() -> Profile:
    p = load_ch()
    v = p.vaud
    st.subheader("Household (Canton Vaud)")
    options = [*v.municipalities, "Other (enter coefficient)"]
    muni = st.selectbox("Municipality", options, index=0)
    if muni in v.municipalities:
        coeff = v.municipalities[muni].communal_coefficient
        property_permille = v.municipalities[muni].property_tax_permille
        st.caption(f"Communal coefficient {coeff:.1%} of the cantonal base tax; cantonal {v.cantonal_coefficient:.0%}.")
    else:
        coeff = pct_slider("Communal coefficient (%)", 40.0, 90.0, 70.0, 0.5)
        property_permille = st.slider("Communal property tax (per mille)", 0.0, 2.0, 1.0, 0.1)
    married = st.toggle("Married / registered partners", value=False)
    earners = st.radio("Earners", [1, 2], index=1, horizontal=True) if married else 1
    children = st.number_input("Children", 0, 6, 0)
    income = money_input("Gross household salary (CHF/yr)", "ch_income", 150_000, 0, 5_000_000, 5_000)
    cash = money_input("Liquid cash (CHF)", "ch_cash", 120_000, 0, 50_000_000, 5_000)
    reserve_months = st.slider("Cash reserve (months of spending)", 3, 24, 6, key="ch_reserve")

    st.subheader("Pillars 2 and 3a")
    has_p2 = st.toggle("Affiliated to a pension fund (pillar 2)", value=True)
    tmp = SwissTax(p, muni if muni in v.municipalities else "Pully", coeff, has_pillar2=has_p2)
    cap = tmp.pillar3a_cap(Household(gross_income=income, living_cost=0, earners=earners))
    p3a = money_input(
        "Pillar 3a contribution (CHF/yr)", "ch_3a", cap, 0, cap, 100, help=f"Cap for this household: {cap:,.0f} CHF."
    )
    p3a_equity = st.toggle("Pillar 3a invested in equities", value=True)
    bvg = (
        pct_slider(
            "Employee pillar-2 contribution (% of salary)",
            0.0,
            15.0,
            7.0,
            0.5,
            help="Depends on age and plan; see your pension certificate.",
        )
        if has_p2
        else 0.0
    )
    potential = (
        money_input("Pillar-2 buy-in potential (CHF)", "ch_buyin_pot", 50_000, 0, 2_000_000, 5_000) if has_p2 else 0.0
    )
    buy_in = money_input("Planned buy-in per year (CHF)", "ch_buyin", 10_000, 0, 500_000, 1_000) if has_p2 else 0.0
    swiss_share = pct_slider(
        "Swiss share of dividends (%)",
        0.0,
        100.0,
        30.0,
        5.0,
        help="Share of dividend income subject to 35 % Swiss withholding tax.",
    )

    tax = SwissTax(
        p,
        muni if muni in v.municipalities else "Pully",
        coeff,
        bvg_employee_rate=bvg,
        swiss_dividend_share=swiss_share,
        has_pillar2=has_p2,
        buy_in_potential=potential,
        annual_buy_in=buy_in,
        pillar3a_in_equities=p3a_equity,
    )
    living = CH_LIVING.get(muni, 6_500) * 12
    h = Household(
        gross_income=income,
        living_cost=living,
        cash=cash,
        reserve_months=reserve_months,
        married=married,
        children=int(children),
        earners=earners,
        planned_contributions={"pillar3a": p3a},
    )
    return Profile(
        "CH",
        tax,
        h,
        "CHF",
        muni,
        {
            "living": living,
            "fixed": 12_000,
            "car": 6_000,
            "home": 0,
            "property_tax": property_permille / 1000,
            "maintenance": 0.008,
            "mortgage_rate": 0.018,
            "target": 3_000_000,
            "public_pension": 30_000,
            "private_pension": 0,
        },
        extras={"pillar3a": p3a, "buy_in": buy_in, "potential": potential},
    )


def render_sidebar() -> Profile:
    with st.sidebar:
        st.title("Household simulator")
        country = (
            st.segmented_control("Country", ["Denmark", "Switzerland"], default="Denmark", key="country") or "Denmark"
        )
        st.divider()
        return denmark_sidebar() if country == "Denmark" else switzerland_sidebar()
