"""Portfolio tracker: positions valued from cached market data, with latent tax per position."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from invest_sim.app import charts
from invest_sim.app.profile import Profile
from invest_sim.app.widgets import fmt_money, money_input
from invest_sim.data.illiquid import (
    PROPERTY_APPRECIATION,
    estimate_alternative_value,
    estimate_private_equity_value,
    estimate_property_value,
)
from invest_sim.data.prices import OFFLINE, POPULAR_TICKERS, PriceStore, summary_stats
from invest_sim.tax.dk import DanishTax

# Fictional demo holdings.
DEMO = {
    "DK": [
        {"ticker": "SXR8.DE", "quantity": 50, "cost_basis": 80_000, "vehicle": "ask"},
        {"ticker": "EUNL.DE", "quantity": 200, "cost_basis": 150_000, "vehicle": "private_etf"},
        {"ticker": "NOVO-B.CO", "quantity": 300, "cost_basis": 150_000, "vehicle": "private_equity"},
        {"ticker": "MSFT", "quantity": 30, "cost_basis": 80_000, "vehicle": "private_equity"},
    ],
    "CH": [
        {"ticker": "CHSPI.SW", "quantity": 300, "cost_basis": 40_000, "vehicle": "taxable_equity"},
        {"ticker": "VWRL.SW", "quantity": 200, "cost_basis": 22_000, "vehicle": "taxable_equity"},
        {"ticker": "NESN.SW", "quantity": 100, "cost_basis": 10_000, "vehicle": "taxable_equity"},
        {"ticker": "MSFT", "quantity": 20, "cost_basis": 6_000, "vehicle": "pillar3a"},
    ],
}


@st.cache_data(ttl=3600, show_spinner=False)
def _history(ticker: str) -> pd.DataFrame:
    df = PriceStore().history(ticker)
    df["source"] = df.attrs.get("source", "")
    return df


@st.cache_data(ttl=3600, show_spinner=False)
def _quote(ticker: str, home: str) -> tuple[float, str, float]:
    store = PriceStore()
    price, source = store.last_price(ticker)
    currency = _currency_of(ticker, home)
    return price, source, store.fx_rate(currency.upper(), home)


def _currency_of(ticker: str, home: str) -> str:
    suffix = ticker.rsplit(".", 1)[-1] if "." in ticker else ""
    guess = {"DE": "EUR", "CO": "DKK", "SW": "CHF", "L": "GBP", "PA": "EUR", "AS": "EUR"}.get(suffix, "USD")
    if OFFLINE:
        return guess
    try:
        import yfinance as yf

        return (yf.Ticker(ticker).fast_info["currency"] or guess).upper()
    except Exception:
        return guess


def latent_tax(profile: Profile, vehicle: str, gain: float) -> float:
    """Tax due if the position were sold today."""
    tax = profile.tax
    if gain <= 0:
        return 0.0
    if isinstance(tax, DanishTax):
        if vehicle == "private_equity":
            return tax.share_income_tax(gain, profile.household.married).tax_paid
        if vehicle == "holding":
            return tax.share_income_tax(gain * (1 - tax.p.corporate.rate), profile.household.married).tax_paid
        return 0.0  # mark-to-market accounts are taxed every year
    return 0.0  # CH: no capital-gains tax on private wealth; 3a is taxed on withdrawal, not per position


def _positions(profile: Profile) -> list[dict]:
    if st.toggle("Use demo holdings (fictional)", value=True):
        return DEMO[profile.country]
    vehicles = [a.key for a in profile.tax.accounts(profile.household)]
    tickers = list(POPULAR_TICKERS[profile.country])
    n = st.number_input("Number of positions", 1, 20, 3)
    out = []
    for i in range(int(n)):
        c = st.columns(4)
        out.append(
            {
                "ticker": c[0].text_input("Ticker", tickers[i % len(tickers)], key=f"tk{i}"),
                "quantity": c[1].number_input("Units", 0.0, 1e7, 100.0, key=f"q{i}"),
                "cost_basis": c[2].number_input(f"Cost ({profile.currency})", 0.0, 1e9, 10_000.0, key=f"cb{i}"),
                "vehicle": c[3].selectbox("Account", vehicles, key=f"v{i}"),
            }
        )
    return out


def render(profile: Profile) -> None:
    cur = profile.currency
    st.header("Portfolio tracker")
    st.caption(
        "Prices come from Yahoo Finance through yfinance (no API key), cached locally as parquet. "
        "Offline, the app falls back to the cache, then to a bundled synthetic sample."
    )
    rows = []
    with st.spinner("Loading prices"):
        for p in _positions(profile):
            price, source, fx = _quote(p["ticker"], cur)
            value = price * p["quantity"] * fx if price == price else 0.0
            gain = value - p["cost_basis"]
            lt = latent_tax(profile, p["vehicle"], gain)
            rows.append(
                {
                    "Ticker": p["ticker"],
                    "Account": p["vehicle"],
                    "Units": p["quantity"],
                    "Price": price,
                    f"FX to {cur}": fx,
                    "Value": value,
                    "Cost": p["cost_basis"],
                    "Gain": gain,
                    "Gain %": gain / p["cost_basis"] if p["cost_basis"] else 0.0,
                    "Latent tax": lt,
                    "Net value": value - lt,
                    "Source": source,
                }
            )
    df = pd.DataFrame(rows)
    if df.empty or df["Value"].sum() <= 0:
        st.info("No market values available.")
        return

    k = st.columns(4)
    k[0].metric("Market value", fmt_money(df["Value"].sum(), cur))
    k[1].metric("Unrealised gain", fmt_money(df["Gain"].sum(), cur), f"{df['Gain'].sum() / df['Cost'].sum():+.1%}")
    k[2].metric("Latent tax", fmt_money(df["Latent tax"].sum(), cur))
    k[3].metric("Value after latent tax", fmt_money(df["Net value"].sum(), cur))

    a, b = st.columns(2)
    with a:
        by_acc = df.groupby("Account")["Value"].sum().sort_values(ascending=False)
        st.plotly_chart(
            charts.hbar(list(by_acc.index), list(by_acc.values), f"Value by account ({cur})", cur),
            width="stretch",
        )
    with b:
        st.plotly_chart(
            charts.bars(
                df,
                "Ticker",
                {"Value": "Market value", "Net value": "After latent tax"},
                f"Value per position ({cur})",
                cur,
                x_title="",
            ),
            width="stretch",
        )
    st.dataframe(
        df.style.format(
            {
                "Units": "{:,.2f}",
                "Price": "{:,.2f}",
                f"FX to {cur}": "{:.4f}",
                "Value": "{:,.0f}",
                "Cost": "{:,.0f}",
                "Gain": "{:+,.0f}",
                "Gain %": "{:+.1%}",
                "Latent tax": "{:,.0f}",
                "Net value": "{:,.0f}",
            }
        ),
        hide_index=True,
        width="stretch",
    )

    st.subheader("Price history and risk statistics")
    stats = []
    for t in df["Ticker"]:
        h = _history(t)
        stats.append({"Ticker": t, **summary_stats(h), "Source": h["source"].iloc[0] if not h.empty else "unavailable"})
    st.dataframe(
        pd.DataFrame(stats).style.format(
            {"cagr": "{:.1%}", "volatility": "{:.1%}", "max_drawdown": "{:.1%}", "years": "{:.1f}"}
        ),
        hide_index=True,
        width="stretch",
    )
    pick = st.selectbox("Show history for", df["Ticker"].tolist())
    hist = _history(pick)
    if not hist.empty:
        hist = hist.assign(Indexed=hist["Close"] / hist["Close"].iloc[0] * 100)
        st.plotly_chart(
            charts.lines(hist, "Date", {"Indexed": pick}, f"{pick}, monthly close (start = 100)", "Index").update_xaxes(
                title=""
            ),
            width="stretch",
        )
        if hist["source"].iloc[0] == "bundled sample":
            st.caption("Synthetic sample data: not real prices.")

    st.subheader("Illiquid assets (estimates)")
    t1, t2, t3 = st.tabs(["Property", "Private equity", "Collectibles"])
    with t1:
        c = st.columns(3)
        kind = c[0].selectbox("Type", list(PROPERTY_APPRECIATION[profile.country]))
        price = c[1].number_input(
            f"Purchase price ({cur})", 0, 50_000_000, 1_500_000 if cur == "CHF" else 3_500_000, 50_000
        )
        year = c[2].number_input("Year bought", 1950, 2026, 2015)
        e = estimate_property_value(price, year, PROPERTY_APPRECIATION[profile.country][kind])
        st.metric("Estimated value", fmt_money(e["value"], cur), f"{e['rate']:.1%} a year assumed")
        st.caption(
            "Denmark: a primary home is exempt from gains tax (parcelhusreglen). Vaud: property gains are "
            "subject to the cantonal property-gains tax, which falls with holding period (not modelled)."
        )
    with t2:
        c = st.columns(3)
        inv = c[0].number_input(f"Invested ({cur})", 0, 10_000_000, 100_000, 10_000)
        y = c[1].number_input("Year invested", 2000, 2026, 2021)
        irr = c[2].slider("Net IRR before fees (%)", 0.0, 25.0, 12.0, 0.5) / 100
        e = estimate_private_equity_value(inv, y, irr)
        st.metric("Estimated NAV", fmt_money(e["nav"], cur), "IRR proxy, not a fund statement")
    with t3:
        c = st.columns(3)
        cls = c[0].selectbox("Class", ["watch", "classic_car", "art", "wine"])
        pp = c[1].number_input(f"Purchase price ({cur})", 0, 5_000_000, 20_000, 1_000)
        y = c[2].number_input("Year bought", 1970, 2026, 2019, key="alt_y")
        e = estimate_alternative_value(pp, y, cls)
        st.metric("Estimated value", fmt_money(e["value"], cur), f"{e['rate']:.0%} a year assumed")

    extra = money_input(f"Add other assets to the total ({cur})", f"{profile.country}_other_assets", 0, 0, 1e9, 10_000)
    total = df["Net value"].sum() + extra
    st.metric("Liquid portfolio after latent tax + other assets", fmt_money(float(np.round(total)), cur))
