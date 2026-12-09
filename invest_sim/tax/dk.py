"""Danish tax system, 2026 rules (simplified).

Accounts
  ask             aktiesparekonto: 17 % mark-to-market, cumulative deposit cap
  private_etf     accumulating ETFs: mark-to-market at share-income rates (27/42 %)
  private_equity  individual shares: dividends taxed yearly, price gains on sale
  holding         holding ApS: 22 % corporate tax mark-to-market, dividend tax on extraction
  bonds           positive capital income (upper-bound rate)

Labour income uses the 2026 structure: AM-bidrag 8 %, bundskat + kommuneskat
above the personal allowance, mellemskat, topskat and toptopskat, capped by the
skatteloft. Interest on debt is worth 33 % (25 % above the threshold).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from invest_sim.core.models import AccountSpec, Household
from invest_sim.tax.base import Array, InvestmentInput, InvestmentTax, LabourInput, LabourTax, TaxSystem
from invest_sim.tax.params import DKParams, load_dk
from invest_sim.tax.schedule import progressive_two_bracket


@dataclass
class TaxResult:
    """Scalar result for the explainer and calculator views."""

    gross_amount: float = 0.0
    tax_paid: float = 0.0
    net_amount: float = 0.0
    effective_rate: float = 0.0
    notes: list[str] = field(default_factory=list)
    breakdown: dict[str, float] = field(default_factory=dict)


def apply_loss_carry(gain: Array, carry: Array) -> tuple[Array, Array]:
    """Offset this year's gain against losses carried forward.

    Returns (taxable gain, new carry). A loss adds to the carry; a gain first uses it up.
    """
    taxable = np.maximum(gain - carry, 0.0)
    new_carry = np.where(gain >= 0, np.maximum(carry - gain, 0.0), carry - gain)
    return taxable, new_carry


class DanishTax(TaxSystem):
    country = "DK"
    currency = "DKK"

    def __init__(
        self,
        params: DKParams | None = None,
        municipal_rate: float | None = None,
        pension_tax_rate: float = 0.37,
        income_tax_adjustment: float = 0.0,
        holding_admin_cost: float | None = None,
        married: bool = False,
    ):
        self.p = params or load_dk()
        self.year = self.p.year
        self.municipal_rate = (
            municipal_rate if municipal_rate is not None else self.p.personal_income.default_municipal_rate
        )
        self.pension_tax_rate = pension_tax_rate
        self.income_tax_adjustment = income_tax_adjustment
        self.holding_admin_cost = (
            holding_admin_cost if holding_admin_cost is not None else self.p.corporate.holding_admin_cost
        )
        self.married = married

    # ── accounts ─────────────────────────────────────────────────────────
    def ask_cap(self, household: Household | None) -> float:
        married = household.married if household is not None else self.married
        return self.p.ask.deposit_cap * (2 if married else 1)

    def accounts(self, household: Household | None = None) -> list[AccountSpec]:
        return [
            AccountSpec("ask", "ASK (17 % mark-to-market)", "equity", "priority", cap_lifetime=self.ask_cap(household)),
            AccountSpec("private_etf", "ETF, private (27/42 % mark-to-market)", "equity", "weighted"),
            AccountSpec("private_equity", "Shares, private (taxed on sale)", "equity", "weighted"),
            AccountSpec("holding", "Holding ApS (22 % + dividend tax)", "equity", "weighted"),
            AccountSpec("bonds", "Bonds / cash-like", "bond", "weighted"),
        ]

    @property
    def typical_effective_rate(self) -> tuple[float, float]:
        return self.p.typical_effective_rate

    def share_threshold(self, married: bool) -> float:
        si = self.p.share_income
        return si.threshold_married if married else si.threshold_single

    # ── scalar helpers (explainer views, tests) ───────────────────────────
    def share_income_tax(self, gain: float, married: bool | None = None) -> TaxResult:
        """Progressive tax on realised gains and dividends: 27 % up to the threshold, 42 % above."""
        married = self.married if married is None else married
        si = self.p.share_income
        thr = self.share_threshold(married)
        if gain <= 0:
            return TaxResult(gross_amount=gain, notes=["No gain, no tax."])
        low = min(gain, thr)
        high = max(0.0, gain - thr)
        tax = low * si.low_rate + high * si.high_rate
        return TaxResult(
            gain,
            tax,
            gain - tax,
            tax / gain,
            notes=[f"{si.low_rate:.0%} on {low:,.0f}", f"{si.high_rate:.0%} on {high:,.0f}", f"threshold {thr:,.0f}"],
            breakdown={"low_bracket_tax": low * si.low_rate, "high_bracket_tax": high * si.high_rate},
        )

    def holding_cascade(self, profit: float, extract_fraction: float = 0.0, married: bool | None = None) -> TaxResult:
        """Corporate tax, admin cost, then share-income tax on the part paid out as dividend."""
        if profit <= 0:
            return TaxResult(gross_amount=profit, notes=["Loss year, no corporate tax."])
        corp = profit * self.p.corporate.rate
        after = profit - corp - self.holding_admin_cost
        dividend = after * extract_fraction
        div = self.share_income_tax(dividend, married)
        total = corp + div.tax_paid + self.holding_admin_cost
        return TaxResult(
            profit,
            total,
            div.net_amount,
            total / profit,
            breakdown={
                "corporate_tax": corp,
                "admin_cost": self.holding_admin_cost,
                "retained": after - dividend,
                "dividend": dividend,
                "dividend_tax": div.tax_paid,
            },
        )

    def holding_breakeven(self, portfolio_value: float, annual_return: float) -> dict:
        """Portfolio size where 42 % private tax minus 22 % corporate tax pays for the admin cost."""
        gain = portfolio_value * annual_return
        private = gain * self.p.share_income.high_rate
        holding = gain * self.p.corporate.rate + self.holding_admin_cost
        diff = self.p.share_income.high_rate - self.p.corporate.rate
        breakeven_gain = self.holding_admin_cost / diff
        return {
            "annual_gain": gain,
            "private_tax": private,
            "holding_tax": holding,
            "annual_tax_saving": private - holding,
            "breakeven_portfolio": breakeven_gain / annual_return if annual_return > 0 else float("inf"),
        }

    def interest_relief(self, interest: Array, married: bool) -> Array:
        ci = self.p.capital_income
        thr = ci.interest_deduction_threshold_married if married else ci.interest_deduction_threshold_single
        return progressive_two_bracket(interest, thr, ci.interest_deduction_low, ci.interest_deduction_high)

    # ── engine interface ─────────────────────────────────────────────────
    def personal_income_tax(self, wage_per_person: Array) -> tuple[Array, Array]:
        """(income tax excluding AM, AM-bidrag) for one person's gross wage."""
        pi = self.p.personal_income
        am = wage_per_person * pi.am_rate
        personal = wage_per_person - am
        base = np.maximum(personal - pi.personal_allowance, 0.0) * (pi.bottom_rate + self.municipal_rate)
        middle_rate = max(0.0, min(pi.middle_rate, pi.tax_ceiling - pi.bottom_rate - self.municipal_rate))
        middle = np.maximum(personal - pi.middle_threshold, 0.0) * middle_rate
        top = np.maximum(personal - pi.top_threshold, 0.0) * pi.top_rate
        toptop = np.maximum(personal - pi.toptop_threshold, 0.0) * pi.toptop_rate
        return base + middle + top + toptop, am

    def labour_tax(self, inp: LabourInput) -> LabourTax:
        h = inp.household
        earners = 2 if (h.married and h.earners >= 2) else 1
        tax_pp, am_pp = self.personal_income_tax(inp.wage / earners)
        income_tax = tax_pp * earners + inp.wage * self.income_tax_adjustment
        pension_tax = inp.pension * self.pension_tax_rate
        relief = self.interest_relief(inp.interest_paid, h.married)
        income_tax = np.maximum(income_tax + pension_tax - relief, 0.0)
        social = am_pp * earners
        return LabourTax(
            income_tax=income_tax,
            social=social,
            interest_relief=relief,
            taxable_income=inp.wage - social + inp.pension,
            breakdown={
                "AM-bidrag": social,
                "Income tax (wages)": tax_pp * earners,
                "Pension tax": pension_tax,
                "Interest relief": -relief,
            },
        )

    def new_state(self, n_paths: int) -> dict:
        return {"carry": {k: np.zeros(n_paths) for k in ("ask", "private_etf", "holding")}}

    def investment_tax(self, inp: InvestmentInput, state: dict) -> InvestmentTax:
        g, carry = inp.gains, state["carry"]
        si = self.p.share_income
        n = len(inp.labour.taxable_income)
        out: dict[str, Array] = {}

        ask_taxable, carry["ask"] = apply_loss_carry(g["ask"], carry["ask"])
        out["ask"] = ask_taxable * self.p.ask.rate

        etf_taxable, carry["private_etf"] = apply_loss_carry(g["private_etf"], carry["private_etf"])
        dividends = np.maximum(inp.income.get("private_equity", np.zeros(n)), 0.0)
        share_income = etf_taxable + dividends
        share_tax = progressive_two_bracket(
            share_income, self.share_threshold(inp.household.married), si.low_rate, si.high_rate
        )
        safe = np.where(share_income > 0, share_income, 1.0)
        out["private_etf"] = np.where(share_income > 0, share_tax * etf_taxable / safe, 0.0)
        out["private_equity"] = share_tax - out["private_etf"]

        hold_taxable, carry["holding"] = apply_loss_carry(g["holding"], carry["holding"])
        admin = np.where(inp.balances["holding"] > 0, self.holding_admin_cost, 0.0)
        out["holding"] = hold_taxable * self.p.corporate.rate + admin

        out["bonds"] = np.maximum(g["bonds"], 0.0) * self.p.capital_income.positive_rate
        return InvestmentTax(per_account=out, wealth_tax=np.zeros(n), withheld=np.zeros(n))

    def liquidation_tax(self, balances: dict[str, Array], basis: dict[str, Array], household: Household) -> Array:
        """Share-income tax on deferred gains (private shares) and on emptying the holding company."""
        si = self.p.share_income
        deferred = np.maximum(balances["private_equity"] - basis["private_equity"], 0.0)
        extracted = np.maximum(balances["holding"] - basis["holding"], 0.0)
        return progressive_two_bracket(
            deferred + extracted, self.share_threshold(household.married), si.low_rate, si.high_rate
        )

    # ── guidance helpers ──────────────────────────────────────────────────
    def marginal_income_rate(self, household: Household) -> float:
        return self.p.capital_income.positive_rate

    def post_tax_return(self, key: str, gross_return: float, household: Household, amount: float = 100_000) -> float:
        amount = max(amount, 1.0)
        gain = amount * gross_return
        if key == "ask":
            return gross_return * (1 - self.p.ask.rate)
        if key == "private_etf":
            return (gain - self.share_income_tax(max(gain, 0.0), household.married).tax_paid) / amount
        if key == "private_equity":
            dy = self.p.equity_dividend_yield
            div_tax = self.share_income_tax(amount * dy, household.married).tax_paid
            return gross_return - div_tax / amount
        if key == "holding":
            return (gain - max(gain, 0.0) * self.p.corporate.rate - self.holding_admin_cost) / amount
        if key == "bonds":
            return gross_return * (1 - self.p.capital_income.positive_rate)
        return gross_return

    def net_interest_rate(self, rate: float, amount: float, household: Household) -> float:
        interest = rate * amount
        if interest <= 0:
            return rate * (1 - self.p.capital_income.interest_deduction_low)
        relief = float(self.interest_relief(np.array([interest]), household.married)[0])
        return rate * (1 - relief / interest)
