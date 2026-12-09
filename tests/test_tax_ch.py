"""Swiss (Vaud, Pully) tax engine: worked examples computed by hand from the 2026 scales."""

import numpy as np
import pytest

from invest_sim.core.models import Household
from invest_sim.tax.base import InvestmentInput, LabourInput
from invest_sim.tax.ch import SwissTax


def a(*x):
    return np.array(x, dtype=float)


SINGLE = Household(gross_income=120_000, living_cost=0)
MARRIED = Household(gross_income=0, living_cost=0, married=True)


@pytest.fixture
def ch():
    return SwissTax(municipality="Pully")


def test_federal_single_100k(ch):
    """Tarif 2026, Art. 36 al. 1 DBG: at 82,100 the tax is 1,502.95, then 6.60 per 100.
    100,000: 1,502.95 + 179 x 6.60 = 1,502.95 + 1,181.40 = 2,684.35
    """
    assert ch.federal_tax(a(100_000), SINGLE)[0] == pytest.approx(2_684.35)


def test_federal_married_with_child_credit(ch):
    """Married tariff: at 148,300 the tax is 5,221, then 11.00 per 100.
    150,000: 5,221 + 17 x 11 = 5,408; one child: 5,408 - 263 = 5,145
    """
    assert ch.federal_tax(a(150_000), MARRIED)[0] == pytest.approx(5_408)
    one_child = Household(gross_income=0, living_cost=0, married=True, children=1)
    assert ch.federal_tax(a(150_000), one_child)[0] == pytest.approx(5_145)


def test_federal_flat_top_rate(ch):
    """Above 794,000 (single) the whole income is taxed at 11.5 %: 1,000,000 -> 115,000."""
    assert ch.federal_tax(a(1_000_000), SINGLE)[0] == pytest.approx(115_000)


def test_vaud_base_tax_single(ch):
    """Vaud scale: at 91,200 base tax 7,621, then 12 per 100.
    100,000: 7,621 + 88 x 12 = 8,677 (family quotient 1.0)
    cantonal = 8,677 x 155 % x (1 - 5 %) = 8,677 x 1.4725 = 12,776.8825
    communal = 8,677 x 61 % (Pully)      =  5,292.97
    """
    assert ch.vaud_base_tax(a(100_000), SINGLE)[0] == pytest.approx(8_677)
    cant, comm = ch.cantonal_communal_tax(a(100_000), SINGLE)
    assert cant[0] == pytest.approx(12_776.8825)
    assert comm[0] == pytest.approx(5_292.97)


def test_vaud_official_example_above_300k(ch):
    """Example printed in the ACI 2026 scale: 427,900 -> 36,335.50 + 127,900 x 15.5 % = 56,160."""
    assert ch.vaud_base_tax(a(427_900), SINGLE)[0] == pytest.approx(56_160)


def test_vaud_family_quotient(ch):
    """Married couple, 180,000: rate read at 180,000 / 1.8 = 100,000, i.e. 8,677 / 100,000 = 8.677 %.
    base = 8.677 % x 180,000 = 15,618.60
    """
    assert ch.vaud_base_tax(a(180_000), MARRIED)[0] == pytest.approx(15_618.60)


def test_wealth_tax(ch):
    """Single, net wealth 500,000: at 355,000 base 635.95, then 3.15 per 1,000.
    base = 635.95 + 145 x 3.15 = 1,092.70; x (155 % + 61 %) = 2,360.232
    Fractions below 1,000 are dropped, so 500,400 gives the same tax.
    Below the exemption (60,000 single, 120,000 couple) the tax is zero.
    """
    assert ch.wealth_tax(a(500_000), SINGLE)[0] == pytest.approx(2_360.232)
    assert ch.wealth_tax(a(500_400), SINGLE)[0] == pytest.approx(2_360.232)
    assert ch.wealth_tax(a(59_000), SINGLE)[0] == 0
    assert ch.wealth_tax(a(100_000), MARRIED)[0] == 0


def test_lump_sum_tax_100k(ch):
    """3a withdrawal of 100,000, single, Pully:
    federal  2,684.35 / 100,000 = 2.68435 %, / 5 -> 536.87
    Vaud     8,677 / 100,000 = 8.677 %, / 5 = 1.7354 %
             cantonal 1.7354 % x 155 % x 100,000 = 2,689.87 (no LRIPP cut on art. 49 income)
             communal 1.7354 % x  61 % x 100,000 = 1,058.594
    total 4,285.334
    """
    parts = ch.lump_sum_tax(a(100_000), SINGLE)
    assert parts["Federal"][0] == pytest.approx(536.87)
    assert parts["Cantonal"][0] == pytest.approx(2_689.87)
    assert sum(v[0] for v in parts.values()) == pytest.approx(4_285.334)


def test_full_labour_tax_worked_example():
    """Single, Pully, salary 120,000, employee BVG 7 %, 3a 7,258.
    social    AHV/IV/EO 5.3 % = 6,360; ALV 1.1 % = 1,320            -> 7,680
    pre-tax   BVG 8,400 + 3a 7,258                                  -> 15,658
    prof.     3 % x (120,000 - 7,680 - 15,658 = 96,662) = 2,899.86
    common deductions 7,680 + 15,658 + 2,899.86 = 26,237.86
    federal   taxable 120,000 - 26,237.86 - 1,800 = 91,962.14
              tax 1,502.95 + (91,962.14 - 82,100) x 6.6 % = 2,153.85124
    Vaud      taxable 120,000 - 26,237.86 - 5,000 = 88,762.14
              base 5,773 + (88,762.14 - 74,400) x 11 % = 7,352.8354
              cantonal x 1.4725 = 10,827.0501; communal x 0.61 = 4,485.2296
    income tax = 2,153.85124 + 10,827.0501 + 4,485.2296 = 17,466.13
    """
    ch = SwissTax(municipality="Pully", bvg_employee_rate=0.07)
    h = Household(gross_income=120_000, living_cost=0, planned_contributions={"pillar3a": 7_258})
    wage = a(120_000)
    planned = ch.planned_contributions(h, wage, ch.new_state(1))
    assert planned["pillar3a"][0] == 7_258 and planned["pillar2"][0] == pytest.approx(8_400)
    lt = ch.labour_tax(LabourInput(h, wage, a(0), planned["pillar3a"] + planned["pillar2"], a(0)))
    assert lt.social[0] == pytest.approx(7_680)
    assert lt.breakdown["Federal"][0] == pytest.approx(2_153.85124)
    assert lt.income_tax[0] == pytest.approx(17_466.13, abs=0.01)


def test_pillar3a_cap_and_earners():
    """Planned 10,000 is capped at 7,258 per earner; a two-earner couple gets 14,516."""
    ch = SwissTax()
    one = Household(gross_income=100_000, living_cost=0, planned_contributions={"pillar3a": 10_000})
    two = Household(
        gross_income=100_000, living_cost=0, married=True, earners=2, planned_contributions={"pillar3a": 20_000}
    )
    assert ch.planned_contributions(one, a(100_000), ch.new_state(1))["pillar3a"][0] == 7_258
    assert ch.planned_contributions(two, a(100_000), ch.new_state(1))["pillar3a"][0] == 14_516
    no_p2 = SwissTax(has_pillar2=False)
    assert no_p2.pillar3a_cap(one) == 36_288


def test_buy_in_limited_by_potential():
    """Potential 15,000, 10,000 a year: 10,000, then 5,000, then nothing."""
    ch = SwissTax(bvg_employee_rate=0.0, buy_in_potential=15_000, annual_buy_in=10_000)
    h = Household(gross_income=100_000, living_cost=0)
    state = ch.new_state(1)
    got = [ch.planned_contributions(h, a(100_000), state)["pillar2"][0] for _ in range(3)]
    assert got == [10_000, 5_000, 0]


def test_contributions_lower_income_tax():
    ch = SwissTax()
    h = Household(gross_income=150_000, living_cost=0)
    z = a(0)
    without = ch.labour_tax(LabourInput(h, a(150_000), z, z, z)).income_tax[0]
    with_3a = ch.labour_tax(LabourInput(h, a(150_000), z, a(7_258), z)).income_tax[0]
    assert 0.2 * 7_258 < without - with_3a < 0.45 * 7_258


def test_dividends_taxed_at_margin_and_withholding(ch):
    """10,000 of dividends, 30 % Swiss: withheld 35 % x 3,000 = 1,050 (refunded next year).
    The income tax on the dividends equals tax(base + 10,000) - tax(base)."""
    ch = SwissTax(swiss_dividend_share=0.3)
    h = Household(gross_income=120_000, living_cost=0)
    z = a(0)
    lab = ch.labour_tax(LabourInput(h, a(120_000), z, z, z))
    keys = ["taxable_equity", "bonds", "pillar3a", "pillar2"]
    bal = {k: a(0) for k in keys} | {"taxable_equity": a(400_000)}
    gains = {k: a(0) for k in keys} | {"taxable_equity": a(26_000)}
    inp = InvestmentInput(h, bal, gains, {"taxable_equity": a(10_000)}, lab, z, z, z)
    out = ch.investment_tax(inp, ch.new_state(1))
    fb, vb = lab.bases["federal"], lab.bases["vaud"]
    expected = sum(ch.income_tax_on(fb + 10_000, vb + 10_000, h).values()) - sum(ch.income_tax_on(fb, vb, h).values())
    assert out.per_account["taxable_equity"][0] == pytest.approx(expected[0])
    assert out.withheld[0] == pytest.approx(1_050)
    # price gains are not taxed: only the dividend part counts
    assert out.per_account["taxable_equity"][0] < 0.4 * 10_000


def test_pension_assets_exempt_from_wealth_tax(ch):
    h = Household(gross_income=0, living_cost=0)
    lab = ch.labour_tax(LabourInput(h, a(0), a(0), a(0), a(0)))
    keys = ["taxable_equity", "bonds", "pillar3a", "pillar2"]
    zero = {k: a(0) for k in keys}
    in_3a = InvestmentInput(h, zero | {"pillar3a": a(500_000)}, zero, {}, lab, a(0), a(0), a(0))
    taxable = InvestmentInput(h, zero | {"taxable_equity": a(500_000)}, zero, {}, lab, a(0), a(0), a(0))
    assert ch.investment_tax(in_3a, {}).wealth_tax[0] == 0
    assert ch.investment_tax(taxable, {}).wealth_tax[0] == pytest.approx(2_360.232)


def test_unknown_municipality_needs_coefficient():
    with pytest.raises(ValueError):
        SwissTax(municipality="Nowhere")
    assert SwissTax(municipality="Nowhere", communal_coefficient=0.7).communal_coefficient == 0.7
