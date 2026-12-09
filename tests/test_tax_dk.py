"""Danish tax engine: worked examples computed by hand (2026 parameters)."""

import numpy as np
import pytest

from invest_sim.core.models import Household
from invest_sim.tax.base import InvestmentInput, LabourInput
from invest_sim.tax.dk import DanishTax, apply_loss_carry


def a(*x):
    return np.array(x, dtype=float)


@pytest.fixture
def dk():
    return DanishTax(municipal_rate=0.25)


def test_share_income_single(dk):
    """100,000 of gains, single, threshold 79,400:
    79,400 x 27 % = 21,438
    20,600 x 42 % =  8,652
    total         = 30,090
    """
    assert dk.share_income_tax(100_000, married=False).tax_paid == pytest.approx(30_090)


def test_share_income_married_uses_double_threshold(dk):
    """Married threshold 158,800, so 100,000 is all at 27 % = 27,000."""
    assert dk.share_income_tax(100_000, married=True).tax_paid == pytest.approx(27_000)


def test_personal_income_tax_700k(dk):
    """One earner, 700,000 gross, municipal 25 %:
    AM-bidrag     8 % x 700,000                       = 56,000
    personal income 700,000 - 56,000                 = 644,000
    bund+kommune  (644,000 - 54,100) x 37.01 %        = 218,321.99
    mellemskat    (644,000 - 641,200) x 7.5 %         = 210.00
      (ceiling 44.57 % - 37.01 % = 7.56 %, so the full 7.5 % applies)
    topskat       below 777,900                       = 0
    income tax excl. AM                               = 218,531.99
    """
    tax, am = dk.personal_income_tax(a(700_000))
    assert am[0] == pytest.approx(56_000)
    assert tax[0] == pytest.approx(218_531.99)


def test_tax_ceiling_caps_middle_tax():
    """Municipal 26 %: bund + kommune = 38.01 %, so mellemskat is cut to 44.57 - 38.01 = 6.56 %.
    1,000,000 gross: personal income 920,000
    base     (920,000 - 54,100) x 38.01 % = 329,128.59
    middle   (920,000 - 641,200) x 6.56 % =  18,289.28
    top      (920,000 - 777,900) x 7.5 %  =  10,657.50
    total                                 = 358,075.37
    """
    tax, _ = DanishTax(municipal_rate=0.26).personal_income_tax(a(1_000_000))
    assert tax[0] == pytest.approx(358_075.37)


def test_interest_relief_tiers(dk):
    """60,000 interest, single: 50,000 x 33 % + 10,000 x 25 % = 16,500 + 2,500 = 19,000."""
    assert dk.interest_relief(a(60_000), married=False)[0] == pytest.approx(19_000)


def test_labour_tax_splits_two_earners(dk):
    """Two earners at 600,000 each pay exactly twice one earner at 600,000."""
    h1 = Household(gross_income=600_000, living_cost=0)
    h2 = Household(gross_income=1_200_000, living_cost=0, married=True, earners=2)
    z = a(0)
    one = dk.labour_tax(LabourInput(h1, a(600_000), z, z, z)).total[0]
    two = dk.labour_tax(LabourInput(h2, a(1_200_000), z, z, z)).total[0]
    assert two == pytest.approx(2 * one)


def test_loss_carry_forward():
    """Gains -10,000, then 4,000, then 8,000:
    year 1: taxable 0, carry 10,000
    year 2: taxable 0, carry 6,000
    year 3: taxable 2,000, carry 0
    """
    carry, taxable = a(0), []
    for g in (-10_000, 4_000, 8_000):
        t, carry = apply_loss_carry(a(g), carry)
        taxable.append(t[0])
    assert taxable == [0, 0, 2_000]
    assert carry[0] == 0


def _inv_input(h, balances, gains, income):
    z = a(0)
    lab = DanishTax().labour_tax(LabourInput(h, z, z, z, z))
    return InvestmentInput(h, balances, gains, income, lab, z, z, z)


def test_etf_and_dividends_share_one_threshold(dk):
    """ETF gain 60,000 + share dividends 40,000 = 100,000 share income -> 30,090 tax,
    split pro rata: ETF 60 % = 18,054, shares 40 % = 12,036."""
    h = Household(gross_income=0, living_cost=0)
    keys = ["ask", "private_etf", "private_equity", "holding", "bonds"]
    bal = {k: a(0) for k in keys}
    gains = {k: a(0) for k in keys} | {"private_etf": a(60_000), "private_equity": a(40_000)}
    income = {"private_equity": a(40_000)}
    out = dk.investment_tax(_inv_input(h, bal, gains, income), dk.new_state(1)).per_account
    assert out["private_etf"][0] == pytest.approx(18_054)
    assert out["private_equity"][0] == pytest.approx(12_036)


def test_holding_admin_cost_only_when_holding_is_used(dk):
    """Regression: the old engine charged the 20,000 admin cost every year even with no holding."""
    h = Household(gross_income=0, living_cost=0)
    keys = ["ask", "private_etf", "private_equity", "holding", "bonds"]
    zero = {k: a(0) for k in keys}
    out = dk.investment_tax(_inv_input(h, zero, zero, {}), dk.new_state(1)).per_account
    assert out["holding"][0] == 0
    funded = zero | {"holding": a(1_000_000)}
    gains = zero | {"holding": a(70_000)}
    out = dk.investment_tax(_inv_input(h, funded, gains, {}), dk.new_state(1)).per_account
    assert out["holding"][0] == pytest.approx(70_000 * 0.22 + 20_000)


def test_holding_breakeven(dk):
    """Admin 20,000 / (42 % - 22 %) = 100,000 of yearly gain; at 7 % that is 1,428,571 of capital."""
    assert dk.holding_breakeven(1_000_000, 0.07)["breakeven_portfolio"] == pytest.approx(1_428_571.43, rel=1e-6)


def test_liquidation_tax_on_deferred_share_gains(dk):
    """Private shares worth 300,000 with basis 200,000: 100,000 gain -> 30,090 (single)."""
    h = Household(gross_income=0, living_cost=0)
    bal = {"private_equity": a(300_000), "holding": a(0)}
    basis = {"private_equity": a(200_000), "holding": a(0)}
    assert dk.liquidation_tax(bal, basis, h)[0] == pytest.approx(30_090)


def test_ask_cap_doubles_for_couples(dk):
    assert dk.account("ask").cap_lifetime == 174_200
    married = Household(gross_income=0, living_cost=0, married=True)
    assert dk.accounts(married)[0].cap_lifetime == 348_400
