"""Simulation engine: accounting invariants and seeded Monte Carlo checks."""

from dataclasses import replace

import numpy as np
import pytest

from invest_sim.core.allocation import glidepath_shift_from_risk, glidepath_weights, normalize_weights
from invest_sim.core.engine import salary_factor, simulate, summarise_monte_carlo
from invest_sim.core.models import AccountSpec, Household, MarketAssumptions, Plan, Regime
from invest_sim.core.regimes import load_regimes
from invest_sim.tax.base import InvestmentTax, LabourTax, TaxSystem
from invest_sim.tax.ch import SwissTax
from invest_sim.tax.dk import DanishTax

FLAT = Regime("Flat", salary_growth=0.0, inflation=0.0)


class NoTax(TaxSystem):
    """A tax system that taxes nothing: isolates the engine's cash-flow accounting."""

    country, currency, year = "XX", "XXX", 2026

    def accounts(self, household=None):
        return [
            AccountSpec("capped", "Capped", "equity", "priority", cap_lifetime=50_000),
            AccountSpec("stocks", "Stocks", "equity", "weighted"),
            AccountSpec("bonds", "Bonds", "bond", "weighted"),
        ]

    def labour_tax(self, inp):
        z = np.zeros_like(inp.wage)
        return LabourTax(z, z, z, inp.wage)

    def investment_tax(self, inp, state):
        z = np.zeros_like(inp.labour.taxable_income)
        return InvestmentTax({k: z for k in inp.balances}, z, z)

    def liquidation_tax(self, balances, basis, household):
        return np.zeros_like(next(iter(balances.values())))

    def marginal_income_rate(self, household):
        return 0.0

    def post_tax_return(self, key, gross_return, household, amount=100_000):
        return gross_return

    def net_interest_rate(self, rate, amount, household):
        return rate

    @property
    def typical_effective_rate(self):
        return (0.0, 1.0)


HH = Household(gross_income=100_000, living_cost=40_000, cash=30_000, reserve_months=3)
PLAN = Plan(10, {"stocks": 0.8, "bonds": 0.2})


def test_money_is_conserved_with_zero_returns_and_tax():
    """No tax, no returns: final net worth = starting cash + 10 x (100,000 - 40,000) = 630,000."""
    res = simulate(HH, PLAN, MarketAssumptions({}), NoTax(), FLAT).frame()
    assert res["Net Worth"].iloc[-1] == pytest.approx(30_000 + 10 * 60_000)
    assert (res["Reserve"] >= HH.reserve_target - 1e-6).all()


def test_priority_account_never_exceeds_cap():
    res = simulate(HH, PLAN, MarketAssumptions({}), NoTax(), FLAT).frame()
    assert res["Balance: capped"].max() == pytest.approx(50_000)


def test_invest_share_keeps_the_rest_in_cash():
    half = replace(HH, invest_share=0.5)
    res = simulate(half, PLAN, MarketAssumptions({}), NoTax(), FLAT).frame()
    initial = HH.cash - HH.reserve_target  # 30,000 - 3 months x 40,000 / 12 = 20,000 invested at the start
    assert res["Portfolio Value"].iloc[-1] == pytest.approx(initial + res["Yearly Investment"].sum())
    assert res["Net Worth"].iloc[-1] == pytest.approx(630_000)


def test_compounding_matches_closed_form():
    """All money in one bucket at 5 %: a single 100,000 deposit grows to 100,000 x 1.05^10."""
    h = Household(gross_income=0, living_cost=0, cash=100_000, reserve_months=0)
    plan = Plan(10, {"stocks": 1.0})
    tax = NoTax()
    tax.accounts = lambda household=None: [AccountSpec("stocks", "Stocks", "equity", "weighted")]
    res = simulate(h, plan, MarketAssumptions({"stocks": 0.05}), tax, FLAT).frame()
    assert res["Portfolio Value"].iloc[-1] == pytest.approx(100_000 * 1.05**10)


def test_glidepath_weights():
    accounts = NoTax().accounts()
    base = {"stocks": 0.8, "bonds": 0.2}
    path = [glidepath_weights(base, y, 10, 0.5, accounts) for y in range(1, 11)]
    assert all(sum(w.values()) == pytest.approx(1.0) for w in path)
    bonds = [w["bonds"] for w in path]
    assert bonds == sorted(bonds)
    assert path[0]["bonds"] == pytest.approx(0.2)
    assert path[-1]["bonds"] == pytest.approx(0.2 + 0.8 * 0.5)
    assert glidepath_shift_from_risk(10) == pytest.approx(0.06)
    assert glidepath_shift_from_risk(1) == pytest.approx(0.60)
    assert glidepath_shift_from_risk(5, enabled=False) == 0
    assert normalize_weights({"a": 0, "b": 0}) == {"a": 0.5, "b": 0.5}


def test_salary_phase_down():
    """Retire in year 5 at 0 % salary with 2 phase-down years: 1, 1, 0.667, 0.333, 0."""
    h = replace(HH, retirement_year=5, phase_down_years=2, salary_after_retirement=0.0)
    got = [salary_factor(y, h) for y in range(1, 6)]
    assert got == pytest.approx([1, 1, 2 / 3, 1 / 3, 0])


MARKET_DK = MarketAssumptions(
    {"ask": 0.07, "private_etf": 0.07, "private_equity": 0.08, "holding": 0.07, "bonds": 0.03},
    {"private_equity": 0.02, "bonds": 0.03},
    volatility=0.15,
)
DK_HH = Household(
    gross_income=1_200_000, living_cost=400_000, fixed_costs=60_000, cash=600_000, married=True, earners=2
)
DK_PLAN = Plan(20, {"private_etf": 0.7, "private_equity": 0.2, "bonds": 0.1}, glidepath_shift=0.3)


def _mc(seed=7, n=500, vol=0.15, regimes=None):
    regimes = regimes or load_regimes()
    return simulate(
        DK_HH,
        DK_PLAN,
        replace(MARKET_DK, volatility=vol),
        DanishTax(),
        regimes,
        {"Base": 0.55, "Bull": 0.25, "Bear": 0.2},
        n_paths=n,
        seed=seed,
    )


def test_monte_carlo_is_reproducible_with_a_seed():
    a, b, c = _mc(seed=7), _mc(seed=7), _mc(seed=8)
    np.testing.assert_array_equal(a.final("Net Worth"), b.final("Net Worth"))
    assert not np.array_equal(a.final("Net Worth"), c.final("Net Worth"))


def test_percentiles_are_ordered():
    fan = summarise_monte_carlo(_mc(), target=10e6).fan
    assert (fan["P5"] <= fan["P10"]).all()
    assert (fan["P10"] <= fan["P50"]).all()
    assert (fan["P50"] <= fan["P90"]).all()
    assert (fan["P90"] <= fan["P95"]).all()


def test_zero_volatility_paths_equal_the_deterministic_run():
    base = load_regimes()["Base"]
    det = simulate(DK_HH, DK_PLAN, replace(MARKET_DK, volatility=0), DanishTax(), base).final("Net Worth")[0]
    mc = simulate(DK_HH, DK_PLAN, replace(MARKET_DK, volatility=0), DanishTax(), base, n_paths=50, seed=3)
    np.testing.assert_allclose(mc.final("Net Worth"), det)


def test_more_volatility_widens_the_distribution():
    base = {"Base": load_regimes()["Base"]}
    lo = summarise_monte_carlo(_mc(vol=0.05, regimes=base), 0)
    hi = summarise_monte_carlo(_mc(vol=0.25, regimes=base), 0)
    assert (hi.p95 - hi.p5) > (lo.p95 - lo.p5)


def test_bear_regime_ends_lower_than_bull():
    r = load_regimes()
    bull = simulate(DK_HH, DK_PLAN, MARKET_DK, DanishTax(), r["Bull"], n_paths=300, seed=1).final("Net Worth")
    bear = simulate(DK_HH, DK_PLAN, MARKET_DK, DanishTax(), r["Bear"], n_paths=300, seed=1).final("Net Worth")
    assert np.median(bear) < np.median(bull)


def test_regime_sampling_follows_probabilities():
    s = summarise_monte_carlo(_mc(n=4000), 0)
    assert s.regime_share["Base"] == pytest.approx(0.55, abs=0.03)
    assert s.regime_share["Bear"] == pytest.approx(0.20, abs=0.03)


def test_ask_filled_first_up_to_household_cap():
    res = simulate(DK_HH, DK_PLAN, replace(MARKET_DK, volatility=0), DanishTax(), FLAT).frame()
    assert res["Balance: ask"].iloc[0] > 0
    # with positive returns the balance can exceed the cap, but deposits cannot: check year 1 deposit
    assert res["Balance: ask"].iloc[0] <= 2 * 174_200 * 1.07 + 1


CH_HH = Household(
    gross_income=150_000, living_cost=70_000, cash=100_000, reserve_months=6, planned_contributions={"pillar3a": 7_258}
)
CH_PLAN = Plan(10, {"taxable_equity": 0.8, "bonds": 0.2})
CH_MARKET = MarketAssumptions(
    {"taxable_equity": 0.06, "bonds": 0.02, "pillar3a": 0.0, "pillar2": 0.0}, {"taxable_equity": 0.025, "bonds": 0.02}
)


def test_pillar3a_accumulates_capped_contributions():
    """3a at zero return: 10 years x 7,258 = 72,580."""
    res = simulate(CH_HH, CH_PLAN, CH_MARKET, SwissTax(bvg_employee_rate=0.0), FLAT).frame()
    assert res["Balance: pillar3a"].iloc[-1] == pytest.approx(72_580)
    assert res["Latent Tax"].iloc[-1] > 0  # lump-sum tax on withdrawal


def test_withholding_is_refunded_the_next_year():
    """Free cash flow in year 2 rises by exactly the tax withheld in year 1."""
    with_wht = simulate(CH_HH, CH_PLAN, CH_MARKET, SwissTax(swiss_dividend_share=0.5), FLAT).frame()
    without = simulate(CH_HH, CH_PLAN, CH_MARKET, SwissTax(swiss_dividend_share=0.0), FLAT).frame()
    withheld_y1 = with_wht["Withholding Receivable"].iloc[0]
    assert withheld_y1 > 0
    assert with_wht["Free Cash Flow"].iloc[1] - without["Free Cash Flow"].iloc[1] == pytest.approx(withheld_y1)


def test_swiss_wealth_tax_kicks_in_as_wealth_grows():
    res = simulate(replace(CH_HH, cash=1_000_000), CH_PLAN, CH_MARKET, SwissTax(), FLAT).frame()
    assert (res["Wealth Tax"] > 0).all()
