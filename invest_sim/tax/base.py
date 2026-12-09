"""The interface every country's tax system implements.

The simulation engine is country-agnostic: once per simulated year it asks the
tax system two questions, both on NumPy arrays with one element per Monte Carlo
path:

1. `labour_tax`: what does the household pay on wages and pensions (income tax,
   social contributions, value of interest deductions)?
2. `investment_tax`: what is due on each account's return this year, plus any
   wealth tax and any withholding that is refunded next year?

At any point `liquidation_tax` gives the tax that would fall due if everything
were cashed out (deferred gains, pension lump sums). That is what turns gross
net worth into net-of-tax net worth.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import numpy as np

from invest_sim.core.models import AccountSpec, Household

Array = np.ndarray


@dataclass
class LabourInput:
    household: Household
    wage: Array  # gross household wages this year
    pension: Array  # gross pension income this year
    pretax_contributions: Array  # deductible contributions (pillar 3a, pillar-2 buy-ins)
    interest_paid: Array  # gross interest on debt


@dataclass
class LabourTax:
    income_tax: Array
    social: Array  # social-security contributions withheld from pay
    interest_relief: Array  # tax saved by deducting interest (already netted in income_tax)
    taxable_income: Array  # income base used for marginal rates on investment income
    breakdown: dict[str, Array] = field(default_factory=dict)
    bases: dict[str, Array] = field(default_factory=dict)  # country-specific taxable bases

    @property
    def total(self) -> Array:
        return self.income_tax + self.social


@dataclass
class InvestmentInput:
    household: Household
    balances: dict[str, Array]  # after this year's contributions, before returns
    gains: dict[str, Array]  # total return in currency (price + income)
    income: dict[str, Array]  # the part of `gains` paid out as dividends or interest
    labour: LabourTax  # this year's labour tax, for marginal-rate calculations
    cash: Array  # liquid reserve at year end
    property_value: Array  # market value of the home
    debt: Array  # mortgage principal


@dataclass
class InvestmentTax:
    per_account: dict[str, Array]
    wealth_tax: Array
    withheld: Array  # withholding tax refunded in the following year


class TaxSystem(ABC):
    country: str
    currency: str
    year: int

    @abstractmethod
    def accounts(self, household: Household | None = None) -> list[AccountSpec]: ...

    def planned_contributions(self, household: Household, wage: Array, state: dict) -> dict[str, Array]:
        """Pre-tax contributions to `planned` accounts this year (default: from the household)."""
        out = {}
        for a in self.accounts(household):
            if a.funding != "planned":
                continue
            amt = np.full_like(wage, household.planned_contributions.get(a.key, 0.0))
            if a.cap_annual is not None:
                amt = np.minimum(amt, a.cap_annual)
            out[a.key] = np.where(wage > 0, amt, 0.0)
        return out

    @abstractmethod
    def labour_tax(self, inp: LabourInput) -> LabourTax: ...

    @abstractmethod
    def investment_tax(self, inp: InvestmentInput, state: dict) -> InvestmentTax: ...

    @abstractmethod
    def liquidation_tax(self, balances: dict[str, Array], basis: dict[str, Array], household: Household) -> Array: ...

    @abstractmethod
    def marginal_income_rate(self, household: Household) -> float:
        """Marginal tax rate on one extra unit of investment income, for guidance."""

    @abstractmethod
    def post_tax_return(self, key: str, gross_return: float, household: Household, amount: float = 100_000) -> float:
        """Approximate annual post-tax return of an account, for leverage guidance."""

    @abstractmethod
    def net_interest_rate(self, rate: float, amount: float, household: Household) -> float:
        """Interest rate after the value of the interest deduction."""

    @property
    @abstractmethod
    def typical_effective_rate(self) -> tuple[float, float]: ...

    def new_state(self, n_paths: int) -> dict:
        """Per-path state carried between years (loss carry-forwards and so on)."""
        return {}

    def effective_labour_rate(self, household: Household) -> float:
        one = np.array([household.gross_income], dtype=float)
        zero = np.zeros(1)
        pretax = sum(self.planned_contributions(household, one, self.new_state(1)).values(), np.zeros(1))
        lt = self.labour_tax(LabourInput(household, one, zero, pretax, zero))
        return float(lt.total[0] / one[0]) if one[0] > 0 else 0.0

    def account(self, key: str) -> AccountSpec:
        for a in self.accounts(None):
            if a.key == key:
                return a
        raise KeyError(key)
