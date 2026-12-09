"""Scenario simulator: deterministic projection under one macro regime."""

from __future__ import annotations

from dataclasses import replace

import pandas as pd
import streamlit as st

from invest_sim.app import charts
from invest_sim.app.profile import Profile
from invest_sim.app.widgets import fmt_money, fmt_pct, money_input, pct_slider
from invest_sim.core.allocation import glidepath_shift_from_risk, normalize_weights
from invest_sim.core.engine import simulate
from invest_sim.core.models import MarketAssumptions, Plan
from invest_sim.core.planning import (
    assumptions_check,
    cash_counterfactual,
    funding_plan,
    invest_vs_prepay,
    leverage_guidance,
)
from invest_sim.core.regimes import load_regimes


def _dk_allocation(profile: Profile) -> tuple[dict, dict, dict]:
    a, b, c = st.columns(3)
    world = a.slider("World / S&P share of non-ASK money (%)", 0, 100, 70)
    pe = a.slider("Single shares / PE share (%)", 0, 100, 20)
    defensive = b.slider("Bonds / cash-like share (%)", 0, 100, 10)
    arch = profile.architecture
    hold_share = (
        b.slider("Holding share of risky money (%)", 0, 100, 50)
        if arch == "Hybrid"
        else (100 if arch == "Holding ApS" else 0)
    )
    world_r = c.slider("World / S&P gross return (% a year)", 0.0, 15.0, 7.0, 0.25) / 100
    pe_prem = c.slider("Single shares premium vs world (pp)", -3.0, 8.0, 2.0, 0.25) / 100
    bond_r = a.slider("Bond return (% a year)", 0.0, 10.0, 3.0, 0.25) / 100
    ask_adj = b.slider("ASK cost / tracking adjustment (pp)", -1.0, 1.0, 0.0, 0.05) / 100
    alpha = c.slider("Holding alpha vs world (pp)", -2.0, 4.0, 0.0, 0.25) / 100

    n = normalize_weights({"world": world, "pe": pe, "def": defensive})
    risky = n["world"] + n["pe"]
    hold = risky * hold_share / 100
    priv = risky - hold
    weights = {
        "private_etf": priv * n["world"] / risky if risky else 0.0,
        "private_equity": priv * n["pe"] / risky if risky else 0.0,
        "holding": hold,
        "bonds": n["def"],
    }
    returns = {
        "ask": world_r + ask_adj,
        "private_etf": world_r,
        "private_equity": world_r + pe_prem,
        "holding": world_r + alpha,
        "bonds": bond_r,
    }
    dy = profile.tax.p.equity_dividend_yield
    return weights, returns, {"private_equity": dy, "bonds": bond_r}


def _ch_allocation(profile: Profile) -> tuple[dict, dict, dict]:
    a, b, c = st.columns(3)
    equity = a.slider("Equity share of taxable money (%)", 0, 100, 80)
    eq_r = b.slider("Equity gross return (% a year)", 0.0, 15.0, 6.5, 0.25) / 100
    dy = b.slider("Dividend yield (% a year)", 0.0, 6.0, 2.5, 0.25) / 100
    bond_r = c.slider("Bond return (% a year)", 0.0, 8.0, 2.0, 0.25) / 100
    p2 = (
        c.slider(
            "Pillar-2 credited rate (% a year)",
            0.0,
            5.0,
            profile.tax.p.social.bvg_min_interest * 100,
            0.25,
            help="BVG minimum rate on the mandatory part is 1.25 % for 2026.",
        )
        / 100
    )
    p3a = eq_r if profile.tax.pillar3a_in_equities else bond_r
    weights = {"taxable_equity": equity / 100, "bonds": 1 - equity / 100}
    returns = {"taxable_equity": eq_r, "bonds": bond_r, "pillar3a": p3a, "pillar2": p2}
    return weights, returns, {"taxable_equity": dy, "bonds": bond_r}


def render(profile: Profile) -> dict:
    tax, cur, d = profile.tax, profile.currency, profile.defaults
    regimes = load_regimes()
    st.header("Scenario simulator")
    st.caption("Gross income -> tax -> spending -> free cash flow -> accounts -> net worth, year by year.")

    top = st.columns(3)
    regime_name = top[0].selectbox("Macro regime", list(regimes))
    regime = regimes[regime_name]
    years = top[1].slider("Horizon (years)", 5, 40, 20)
    top[2].caption(
        f"{regime_name}: salary growth {regime.salary_growth:.1%}, inflation {regime.inflation:.1%}, "
        f"return shift {regime.return_shift:+.1%}, rate shift {regime.rate_shift:+.1%}"
    )

    with st.expander("Spending and housing", expanded=False):
        a, b, c = st.columns(3)
        living = money_input(f"Living costs ({cur}/yr)", f"{profile.country}_living", d["living"], 0, 5e6, 5_000)
        fixed = money_input(f"Large fixed costs ({cur}/yr)", f"{profile.country}_fixed", d["fixed"], 0, 2e6, 1_000)
        with b:
            car = money_input(f"Car depreciation ({cur}/yr)", f"{profile.country}_car", d["car"], 0, 1e6, 1_000)
            extra = money_input(f"Other net cash flow ({cur}/yr)", f"{profile.country}_extra", 0, -2e6, 2e6, 1_000)
        with c:
            home = money_input(f"Home value ({cur})", f"{profile.country}_home", d["home"], 0, 5e7, 50_000)
        with a:
            appreciation = pct_slider("Home price growth (%)", -5.0, 10.0, 3.0)
        with b:
            prop_tax = pct_slider("Property tax (% of value)", 0.0, 2.5, round(d["property_tax"] * 100, 2), 0.01)
        with c:
            maint = pct_slider("Maintenance (% of value)", 0.0, 2.5, round(d["maintenance"] * 100, 2), 0.05)

    with st.expander("Working life and pensions", expanded=False):
        a, b, c = st.columns(3)
        retire = a.toggle("Plan a phase-down / retirement", value=False)
        retire_in = a.slider("Retire in (years)", 0, years, min(10, years)) if retire else None
        phase = b.slider("Phase-down years before retirement", 0, 15, 3) if retire else 0
        after = b.slider("Salary after retirement (% of today)", 0, 100, 0, 5) if retire else 100
        with c:
            pub = money_input(
                f"Public pension ({cur}/yr)", f"{profile.country}_pub", d["public_pension"], 0, 2e6, 1_000
            )
            priv = money_input(
                f"Other pension ({cur}/yr)", f"{profile.country}_priv", d["private_pension"], 0, 3e6, 1_000
            )

    with st.expander("Cash policy and leverage", expanded=False):
        a, b, c = st.columns(3)
        cash_rate = pct_slider("Interest on cash (%)", 0.0, 8.0, 1.5, 0.1)
        invest_share = a.slider("Share of surplus above the reserve that is invested (%)", 0, 100, 80, 5) / 100
        ltv = b.slider("Borrow against the home (LTV %)", 0, 80, 0, 5) / 100
        rate = pct_slider("Mortgage rate (%)", 0.5, 8.0, d["mortgage_rate"] * 100, 0.05)
        accounts = [x for x in tax.accounts(profile.household) if x.funding != "planned"]
        lev_target = c.selectbox(
            "Borrowed money goes to", [x.key for x in accounts], format_func=lambda k: tax.account(k).label
        )

    st.subheader("Allocation and returns")
    g1, g2 = st.columns(2)
    glide_on = g1.toggle("Glidepath: shift new money to bonds over time", value=True)
    comfort = g2.slider("Risk comfort (1 low, 10 high)", 1, 10, 6)
    shift = glidepath_shift_from_risk(comfort, glide_on)
    st.caption(f"By the horizon, {shift:.0%} of the equity weight for new money has moved to bonds.")
    weights, returns, yields = _dk_allocation(profile) if profile.country == "DK" else _ch_allocation(profile)

    h = replace(
        profile.household,
        living_cost=living,
        fixed_costs=fixed,
        car_cost=car,
        extra_cashflow=extra,
        home_value=home,
        property_appreciation=appreciation,
        property_tax_rate=prop_tax,
        maintenance_rate=maint,
        mortgage=home * ltv,
        mortgage_rate=rate,
        invest_share=invest_share,
        retirement_year=(retire_in + 1) if retire else None,
        phase_down_years=phase,
        salary_after_retirement=after / 100,
        public_pension=pub,
        private_pension=priv,
    )
    plan = Plan(years, weights, shift)
    market = MarketAssumptions(returns, yields)
    res = simulate(h, plan, market, tax, regime)
    df = res.frame()
    real = df["Price Index"]

    eff = tax.effective_labour_rate(h)
    k = st.columns(4)
    k[0].metric(f"Net worth, year {years}", fmt_money(df["Net Worth"].iloc[-1], cur))
    k[1].metric("After tax due on liquidation", fmt_money(df["Net Worth After Tax"].iloc[-1], cur))
    k[2].metric("In today's money", fmt_money(df["Net Worth After Tax"].iloc[-1] / real.iloc[-1], cur))
    taxes = df[["Income Tax", "Social Contributions", "Investment Tax", "Wealth Tax"]].sum().sum()
    k[3].metric("Tax and social paid over the horizon", fmt_money(taxes, cur))

    st.subheader("Year 1 cash flow")
    y1 = df.iloc[0]
    items = {
        "Wages": y1["Gross Labour Income"],
        "Pensions": y1["Pension Income"],
        "Other": extra,
        "Income tax": -y1["Income Tax"],
        "Social": -y1["Social Contributions"],
        "Pension contributions": -y1["Pre-tax Contributions"],
        "Interest": -y1["Interest Paid"],
        "Living and fixed": -y1["Living Costs"],
        "Property": -y1["Property Costs"],
    }
    items = {k_: float(v) for k_, v in items.items() if abs(v) > 0.5}
    st.plotly_chart(
        charts.waterfall(list(items), list(items.values()), f"From gross income to free cash flow ({cur})", cur),
        width="stretch",
    )

    score, warnings = assumptions_check(h, eff, returns, ltv, rate, tax.typical_effective_rate)
    lev = leverage_guidance(tax, h, lev_target, returns.get(lev_target, 0.0), rate + regime.rate_shift, h.mortgage)
    a, b = st.columns(2)
    with a:
        st.markdown(f"**Assumptions check: {score}/100**")
        for w in warnings:
            st.warning(w)
        if not warnings:
            st.success("Assumptions are within a realistic range.")
    with b:
        st.markdown("**Leverage guidance (post-tax)**")
        m = st.columns(3)
        m[0].metric("Post-tax return", fmt_pct(lev.post_tax_return, 2))
        m[1].metric("Net borrowing rate", fmt_pct(lev.net_rate, 2))
        m[2].metric("Spread", fmt_pct(lev.spread, 2))
        {"bad": st.error, "caution": st.warning, "ok": st.success}[lev.level](lev.guidance)

    st.subheader("Net worth")
    df["Real After Tax"] = df["Net Worth After Tax"] / real
    st.plotly_chart(
        charts.lines(
            df,
            "Year",
            {
                "Net Worth": "Net worth",
                "Net Worth After Tax": "After liquidation tax",
                "Real After Tax": "After tax, today's money",
            },
            f"Net worth ({cur})",
            cur,
            dashed={"Real After Tax"},
        ),
        width="stretch",
    )
    bal_cols = {f"Balance: {x.key}": x.label for x in res.accounts if df[f"Balance: {x.key}"].abs().sum() > 0}
    if bal_cols:
        st.plotly_chart(
            charts.stacked_area(df, "Year", bal_cols, f"Investments by account ({cur})", cur), width="stretch"
        )

    a, b = st.columns(2)
    with a:
        st.plotly_chart(
            charts.bars(
                df,
                "Year",
                {"Free Cash Flow": "Free cash flow", "Yearly Investment": "Invested"},
                f"Cash flow ({cur})",
                cur,
            ),
            width="stretch",
        )
    with b:
        st.plotly_chart(
            charts.bars(
                df,
                "Year",
                {
                    "Income Tax": "Income tax",
                    "Social Contributions": "Social",
                    "Investment Tax": "Investment tax",
                    "Wealth Tax": "Wealth tax",
                },
                f"Taxes paid ({cur})",
                cur,
                stacked=True,
            ),
            width="stretch",
        )

    st.subheader("Leverage scenarios")
    rows, paths = [], {}
    for l in (0, 30, 60):
        r = simulate(replace(h, mortgage=home * l / 100), plan, market, tax, regime).frame()
        paths[f"{l}% LTV"] = r["Net Worth After Tax"]
        rows.append(
            {
                "LTV": f"{l}%",
                "Borrowed": home * l / 100,
                "Net interest yr 1": r["Interest Paid"].iloc[0] - r["Interest Relief"].iloc[0],
                f"Net worth after tax, yr {years}": r["Net Worth After Tax"].iloc[-1],
            }
        )
    ltv_df = pd.DataFrame(rows)
    ltv_df["vs 0% LTV"] = ltv_df.iloc[:, 3] - ltv_df.iloc[0, 3]
    st.dataframe(ltv_df.style.format({c_: "{:,.0f}" for c_ in ltv_df.columns[1:]}), hide_index=True, width="stretch")
    lp = pd.DataFrame({"Year": df["Year"], **paths})
    st.plotly_chart(
        charts.lines(lp, "Year", {c_: c_ for c_ in paths}, f"Net worth after tax by leverage ({cur})", cur),
        width="stretch",
    )
    if home <= 0:
        st.caption("Home value is zero, so the leverage scenarios are identical.")

    st.subheader("Counterfactual: keep everything in cash")
    cash_df = cash_counterfactual(
        years, h.cash + sum(h.starting_balances.values()), df["Free Cash Flow"].to_numpy(), cash_rate, regime.inflation
    )
    cmp = pd.DataFrame(
        {
            "Year": df["Year"],
            "Cash (real)": cash_df["Cash Real"],
            "Invested, financial assets (real)": (df["Net Worth After Tax"] - df["Property Value"] + h.mortgage) / real,
        }
    )
    st.plotly_chart(
        charts.lines(
            cmp,
            "Year",
            {"Invested, financial assets (real)": "Invested", "Cash (real)": "Cash only"},
            f"Financial wealth in today's money ({cur})",
            cur,
        ),
        width="stretch",
    )

    st.subheader("Sensitivity to the yearly savings amount")
    base_inv = float(df["Yearly Investment"].iloc[1:].mean()) if years > 1 else float(df["Yearly Investment"].mean())
    sens_rows, sens_paths = [], {}
    for mult in (0.5, 0.75, 1.0, 1.25, 1.5):
        delta = base_inv * (mult - 1)
        r = simulate(replace(h, extra_cashflow=extra + delta), plan, market, tax, regime).frame()
        end_real = r["Net Worth After Tax"].iloc[-1] / r["Price Index"].iloc[-1]
        sens_paths[f"{mult:.2f}x"] = r["Net Worth After Tax"] / r["Price Index"]
        sens_rows.append({"Savings / yr": base_inv * mult, "Multiplier": mult, "End net worth (real)": end_real})
    sens = pd.DataFrame(sens_rows)
    sens["vs baseline"] = (
        sens["End net worth (real)"] - sens.loc[sens["Multiplier"] == 1.0, "End net worth (real)"].iloc[0]
    )
    st.dataframe(
        sens.style.format(
            {
                "Savings / yr": "{:,.0f}",
                "Multiplier": "{:.2f}x",
                "End net worth (real)": "{:,.0f}",
                "vs baseline": "{:+,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )
    sp = pd.DataFrame({"Year": df["Year"], **sens_paths})
    st.plotly_chart(
        charts.lines(
            sp, "Year", {c_: f"{c_} savings" for c_ in sens_paths}, f"Net worth after tax, today's money ({cur})", cur
        ),
        width="stretch",
    )

    st.subheader("Plan")
    capacity = max(0.0, base_inv)
    plan_df = funding_plan(tax, h, weights, capacity, profile.cap_room)
    st.dataframe(plan_df.style.format({"Now": "{:,.0f}", "Monthly": "{:,.0f}"}), hide_index=True, width="stretch")

    w_norm = normalize_weights(weights)
    port_ret = sum(w_norm.get(k_, 0) * tax.post_tax_return(k_, returns.get(k_, 0), h) for k_ in w_norm)
    net_debt_rate = tax.net_interest_rate(rate + regime.rate_shift, max(h.mortgage, 1.0), h)
    debt = invest_vs_prepay(capacity, years, port_ret, net_debt_rate)
    st.markdown(
        f"**Invest or pay down debt?** Expected post-tax portfolio return {fmt_pct(port_ret, 2)} vs "
        f"net borrowing rate {fmt_pct(net_debt_rate, 2)}: **{debt['recommendation']}** "
        f"(difference after {years} years: {fmt_money(debt['value_delta'], cur)})."
    )

    st.subheader("Export for an adviser")
    assumptions = pd.DataFrame(
        {
            "Parameter": [
                "Country",
                "Place",
                "Regime",
                "Horizon",
                "Gross income",
                "Effective tax",
                "Living costs",
                "Reserve target",
                "LTV",
                "Mortgage rate",
                "Glidepath shift",
                "Assumptions score",
            ],
            "Value": [
                profile.country,
                profile.place,
                regime_name,
                years,
                h.gross_income,
                round(eff, 4),
                living,
                h.reserve_target,
                ltv,
                rate,
                shift,
                score,
            ],
        }
    )
    note = (
        f"Country: {profile.country} ({profile.place}) | Regime: {regime_name} | Horizon: {years} years\n"
        f"Net worth year {years}: {df['Net Worth'].iloc[-1]:,.0f} {cur}; after liquidation tax "
        f"{df['Net Worth After Tax'].iloc[-1]:,.0f} {cur}\n"
        f"Debt guidance: {debt['recommendation']} | Assumptions score: {score}/100\n"
        f"Warnings: {'; '.join(warnings) if warnings else 'none'}\n"
        "Educational model, not tax advice.\n"
    )
    e = st.columns(3)
    e[0].download_button("Assumptions (CSV)", assumptions.to_csv(index=False).encode(), "assumptions.csv", "text/csv")
    e[1].download_button("Yearly projection (CSV)", df.to_csv(index=False).encode(), "projection.csv", "text/csv")
    e[2].download_button("Adviser note (TXT)", note.encode(), "advisor_note.txt", "text/plain")

    return {
        "household": h,
        "plan": plan,
        "market": market,
        "regime": regime_name,
        "currency": cur,
        "target": profile.defaults["target"],
    }
