"""Swiss tax system for a resident household, Canton Vaud by default (2026).

Structure (simplified, but each level is computed the way the law builds it):

  Federal income tax   Art. 36 DBG scale (single or married tariff) on federal
                       taxable income, minus a credit per child.
  Cantonal + communal  Vaud base tax from the art. 47 LI scale. The rate is read
                       at taxable income / family quotient and applied to the full
                       income. Base tax x cantonal coefficient (155 %, less the 5 %
                       LRIPP cut) + base tax x communal coefficient (Pully 61 %).
  Wealth tax           Cantonal and communal only. Vaud wealth scale x (cantonal +
                       communal coefficient), nothing below the exemption. Pillar
                       2 and 3a assets are exempt.
  Capital gains        None for private investors (Art. 16 al. 3 DBG). The
                       professional-trader exception (ESTV circular 36) is not modelled.
  Dividends/interest   Taxed as ordinary income at the marginal rate. 35 % Swiss
                       withholding tax is deducted at source and refunded the next
                       year through the tax return.
  Pillar 3a / 2        Contributions and buy-ins are deductible; growth is untaxed;
                       withdrawal is taxed separately as a lump sum at 1/5 of the
                       scale rates (federal Art. 38 DBG, Vaud art. 49 LI).

Social contributions (AHV/IV/EO, ALV) and the employee pillar-2 contribution come
off gross pay and are deductible.
"""

from __future__ import annotations

import numpy as np

from invest_sim.core.models import AccountSpec, Household
from invest_sim.tax.base import Array, InvestmentInput, InvestmentTax, LabourInput, LabourTax, TaxSystem
from invest_sim.tax.params import CHParams, load_ch
from invest_sim.tax.schedule import PiecewiseSchedule

PROFESSIONAL_TRADER_NOTE = (
    "Capital gains on private wealth are tax-free (Art. 16 al. 3 DBG). The tax office can "
    "treat a person as a professional securities trader, making gains taxable as self-employed "
    "income. ESTV circular 36 rules this out if ALL of these hold: holding period of at least 6 "
    "months; yearly transaction volume at most 5x the portfolio at the start of the year; gains "
    "below 50 % of net income; investments not debt-financed (or investment income above the "
    "interest paid); derivatives used only to hedge your own positions."
)

WITHHOLDING_NOTE = (
    "Swiss dividends (and Swiss bank interest above CHF 200) arrive net of 35 % withholding tax. "
    "A resident who declares the income in the securities list of the tax return gets the 35 % "
    "back as a refund or a credit against the tax bill, normally the following year. The "
    "dividend itself is still taxed as income at the marginal rate."
)


class SwissTax(TaxSystem):
    country = "CH"
    currency = "CHF"

    def __init__(
        self,
        params: CHParams | None = None,
        municipality: str = "Pully",
        communal_coefficient: float | None = None,
        bvg_employee_rate: float | None = None,
        swiss_dividend_share: float = 0.3,
        has_pillar2: bool = True,
        buy_in_potential: float = 0.0,
        annual_buy_in: float = 0.0,
        pillar3a_in_equities: bool = True,
    ):
        self.p = params or load_ch()
        self.year = self.p.year
        self.canton = self.p.canton
        self.municipality = municipality
        muni = self.p.vaud.municipalities.get(municipality)
        if communal_coefficient is None:
            if muni is None:
                raise ValueError(f"unknown municipality {municipality!r}; pass communal_coefficient")
            communal_coefficient = muni.communal_coefficient
        self.communal_coefficient = communal_coefficient
        self.bvg_employee_rate = (
            (bvg_employee_rate if bvg_employee_rate is not None else self.p.social.bvg_employee_default)
            if has_pillar2
            else 0.0
        )
        self.swiss_dividend_share = swiss_dividend_share
        self.has_pillar2 = has_pillar2
        self.buy_in_potential = buy_in_potential if has_pillar2 else 0.0
        self.annual_buy_in = annual_buy_in if has_pillar2 else 0.0
        self.pillar3a_in_equities = pillar3a_in_equities

        f, v = self.p.federal, self.p.vaud
        self.fed_single = PiecewiseSchedule.from_knots(f.single_knots, f.top_rate)
        self.fed_married = PiecewiseSchedule.from_knots(f.married_knots, f.top_rate)
        self.vd_income = PiecewiseSchedule.from_knots(v.income_knots, v.income_top_rate)
        self.vd_wealth = PiecewiseSchedule.from_knots(v.wealth_knots, v.wealth_top_rate)

    # ── accounts ─────────────────────────────────────────────────────────
    def pillar3a_cap(self, household: Household | None) -> float:
        per_person = self.p.pillar3a.cap_with_pillar2 if self.has_pillar2 else self.p.pillar3a.cap_without_pillar2
        earners = household.earners if household is not None else 1
        return per_person * max(1, earners)

    def accounts(self, household: Household | None = None) -> list[AccountSpec]:
        return [
            AccountSpec("taxable_equity", "Securities, taxable (no capital-gains tax)", "equity", "weighted"),
            AccountSpec("bonds", "Bonds / cash-like", "bond", "weighted"),
            AccountSpec(
                "pillar3a",
                "Pillar 3a (deductible, lump-sum tax)",
                "equity" if self.pillar3a_in_equities else "bond",
                "planned",
                cap_annual=self.pillar3a_cap(household),
                wealth_tax_exempt=True,
            ),
            AccountSpec("pillar2", "Pillar 2 (contributions + buy-ins)", "pension", "planned", wealth_tax_exempt=True),
        ]

    @property
    def typical_effective_rate(self) -> tuple[float, float]:
        return self.p.typical_effective_rate

    def new_state(self, n_paths: int) -> dict:
        return {"buy_in_left": np.full(n_paths, float(self.buy_in_potential))}

    def planned_contributions(self, household: Household, wage: Array, state: dict) -> dict[str, Array]:
        working = wage > 0
        cap = self.pillar3a_cap(household)
        p3a = np.where(working, min(household.planned_contributions.get("pillar3a", cap), cap), 0.0)
        buy_in = np.where(working, np.minimum(self.annual_buy_in, state["buy_in_left"]), 0.0)
        state["buy_in_left"] = state["buy_in_left"] - buy_in
        return {"pillar3a": p3a, "pillar2": wage * self.bvg_employee_rate + buy_in}

    # ── income tax building blocks ───────────────────────────────────────
    def family_quotient(self, household: Household) -> float:
        v = self.p.vaud
        base = v.family_quotient_married if household.married else v.family_quotient_single
        return base + v.family_quotient_per_child * household.children

    def federal_tax(self, taxable: Array, household: Household) -> Array:
        sched = self.fed_married if (household.married or household.children) else self.fed_single
        return np.maximum(sched(taxable) - self.p.federal.child_tax_credit * household.children, 0.0)

    def vaud_base_tax(self, taxable: Array, household: Household) -> Array:
        """Cantonal base tax (coefficient 100 %), rate set by the family quotient."""
        taxable = np.maximum(np.asarray(taxable, dtype=float), 0.0)
        return self.vd_income.average_rate(taxable / self.family_quotient(household)) * taxable

    def cantonal_communal_tax(self, taxable: Array, household: Household) -> tuple[Array, Array]:
        v = self.p.vaud
        base = self.vaud_base_tax(taxable, household)
        cantonal = base * v.cantonal_coefficient * (1 - v.cantonal_income_reduction)
        communal = base * self.communal_coefficient
        return cantonal, communal

    def income_tax_on(self, fed_taxable: Array, vd_taxable: Array, household: Household) -> dict[str, Array]:
        fed = self.federal_tax(fed_taxable, household)
        cant, comm = self.cantonal_communal_tax(vd_taxable, household)
        return {"Federal": fed, "Cantonal": cant, "Communal": comm}

    def social_contributions(self, wage: Array, household: Household) -> dict[str, Array]:
        s = self.p.social
        earners = max(1, household.earners)
        return {
            "AHV/IV/EO": wage * s.ahv_iv_eo_employee,
            "ALV": np.minimum(wage / earners, s.alv_ceiling) * earners * s.alv_employee,
        }

    def deductions(
        self, wage: Array, social: Array, pretax: Array, interest: Array, household: Household
    ) -> tuple[Array, Array]:
        """(federal deductions, Vaud deductions) in currency."""
        f, v, pe = self.p.federal, self.p.vaud, self.p.professional_expenses
        earners = max(1, household.earners)
        net_pp = (wage - social - pretax) / earners
        professional = np.where(wage > 0, np.clip(net_pp * pe.rate, pe.min, pe.max) * earners, 0.0)
        interest_ded = np.minimum(interest, self.p.interest_deduction_cap_extra)
        common = social + pretax + professional + interest_ded
        married = household.married
        fed = (
            common
            + (f.insurance_deduction_married if married else f.insurance_deduction_single)
            + (f.married_deduction if married else 0.0)
            + f.child_deduction * household.children
        )
        vd = (
            common
            + (v.health_insurance_deduction_married if married else v.health_insurance_deduction_single)
            + v.health_insurance_deduction_child * household.children
        )
        return fed, vd

    # ── engine interface ─────────────────────────────────────────────────
    def labour_tax(self, inp: LabourInput) -> LabourTax:
        h = inp.household
        social_parts = self.social_contributions(inp.wage, h)
        social = sum(social_parts.values())
        gross = inp.wage + inp.pension

        def taxes(interest: Array) -> tuple[dict[str, Array], Array, Array]:
            fed_d, vd_d = self.deductions(inp.wage, social, inp.pretax_contributions, interest, h)
            fed_t = np.maximum(gross - fed_d, 0.0)
            vd_t = np.maximum(gross - vd_d, 0.0)
            return self.income_tax_on(fed_t, vd_t, h), fed_t, vd_t

        parts, fed_t, vd_t = taxes(inp.interest_paid)
        income_tax = sum(parts.values())
        no_interest, _, _ = taxes(np.zeros_like(inp.interest_paid))
        relief = sum(no_interest.values()) - income_tax
        return LabourTax(
            income_tax=income_tax,
            social=social,
            interest_relief=relief,
            taxable_income=fed_t,
            breakdown={**parts, **social_parts},
            bases={"federal": fed_t, "vaud": vd_t},
        )

    def wealth_tax(self, net_wealth: Array, household: Household) -> Array:
        v = self.p.vaud
        w = np.maximum(np.asarray(net_wealth, dtype=float), 0.0)
        w = np.floor(w / 1000) * 1000  # fractions below CHF 1,000 are dropped
        exemption = v.wealth_exemption_married if household.married else v.wealth_exemption_single
        base = np.where(w >= exemption, self.vd_wealth(w), 0.0)
        return base * (v.cantonal_coefficient + self.communal_coefficient)

    def investment_tax(self, inp: InvestmentInput, state: dict) -> InvestmentTax:
        h = inp.household
        n = len(inp.labour.taxable_income)
        dividends = np.maximum(inp.income.get("taxable_equity", np.zeros(n)), 0.0)
        interest = np.maximum(inp.income.get("bonds", np.zeros(n)), 0.0)
        extra = dividends + interest
        fed_b, vd_b = inp.labour.bases["federal"], inp.labour.bases["vaud"]
        before = sum(self.income_tax_on(fed_b, vd_b, h).values())
        after = sum(self.income_tax_on(fed_b + extra, vd_b + extra, h).values())
        inv_tax = after - before
        safe = np.where(extra > 0, extra, 1.0)
        per = {
            "taxable_equity": np.where(extra > 0, inv_tax * dividends / safe, 0.0),
            "bonds": np.where(extra > 0, inv_tax * interest / safe, 0.0),
            "pillar3a": np.zeros(n),
            "pillar2": np.zeros(n),
        }
        taxable_wealth = inp.cash + inp.property_value * self.p.property_fiscal_value_ratio - inp.debt
        for a in self.accounts(h):
            if not a.wealth_tax_exempt:
                taxable_wealth = taxable_wealth + inp.balances[a.key] + inp.gains[a.key]
        withheld = dividends * self.swiss_dividend_share * self.p.withholding_tax.rate
        return InvestmentTax(per_account=per, wealth_tax=self.wealth_tax(taxable_wealth, h), withheld=withheld)

    def lump_sum_tax(self, amount: Array, household: Household) -> dict[str, Array]:
        """Separate tax on a pension capital withdrawal (3a and/or pillar 2) in one year."""
        f, v = self.p.federal, self.p.vaud
        amount = np.maximum(np.asarray(amount, dtype=float), 0.0)
        sched = self.fed_married if (household.married or household.children) else self.fed_single
        fed = sched.average_rate(amount) * f.lump_sum_rate_fraction * amount
        vd_rate = self.vd_income.average_rate(amount) * v.lump_sum_rate_fraction
        cantonal = vd_rate * v.cantonal_coefficient * amount  # LRIPP cut excludes art. 49 income
        communal = vd_rate * self.communal_coefficient * amount
        return {"Federal": fed, "Cantonal": cantonal, "Communal": communal}

    def liquidation_tax(self, balances: dict[str, Array], basis: dict[str, Array], household: Household) -> Array:
        lump = balances["pillar3a"] + balances["pillar2"]
        return sum(self.lump_sum_tax(lump, household).values())

    # ── guidance helpers ──────────────────────────────────────────────────
    def _bases_for(self, household: Household) -> LabourTax:
        wage = np.array([household.gross_income], dtype=float)
        pretax = sum(self.planned_contributions(household, wage, self.new_state(1)).values())
        return self.labour_tax(LabourInput(household, wage, np.zeros(1), pretax, np.zeros(1)))

    def marginal_income_rate(self, household: Household) -> float:
        lt = self._bases_for(household)
        fb, vb = lt.bases["federal"], lt.bases["vaud"]
        step = 1000.0
        t0 = sum(self.income_tax_on(fb, vb, household).values())
        t1 = sum(self.income_tax_on(fb + step, vb + step, household).values())
        return float((t1 - t0)[0] / step)

    def post_tax_return(
        self,
        key: str,
        gross_return: float,
        household: Household,
        amount: float = 100_000,
        dividend_yield: float = 0.025,
    ) -> float:
        m = self.marginal_income_rate(household)
        if key == "taxable_equity":
            return gross_return - dividend_yield * m
        if key == "bonds":
            return gross_return * (1 - m)
        return gross_return

    def net_interest_rate(self, rate: float, amount: float, household: Household) -> float:
        return rate * (1 - self.marginal_income_rate(household))
