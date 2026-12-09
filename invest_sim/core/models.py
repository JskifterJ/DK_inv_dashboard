"""Typed inputs for the simulation engine.

Everything the engine needs is passed in through these frozen dataclasses, so a
run is fully described by (Household, Plan, MarketAssumptions, regimes, seed).
Monetary values are in the tax system's currency (DKK or CHF).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

AssetClass = Literal["equity", "bond", "pension"]
Funding = Literal["priority", "weighted", "planned"]


@dataclass(frozen=True)
class AccountSpec:
    """One investment bucket offered by a tax system.

    funding:
      priority  filled first from investable cash, up to its cap (DK ASK)
      weighted  receives the remainder according to the plan weights
      planned   receives a fixed, pre-tax annual amount (CH pillar 3a, pillar 2)
    """

    key: str
    label: str
    asset_class: AssetClass
    funding: Funding
    cap_lifetime: float | None = None
    cap_annual: float | None = None
    wealth_tax_exempt: bool = False


@dataclass(frozen=True)
class Regime:
    name: str
    salary_growth: float
    inflation: float
    return_shift: float = 0.0
    rate_shift: float = 0.0
    house_shift: float = 0.0
    vol_multiplier: float = 1.0


@dataclass(frozen=True)
class Household:
    """A household's cash-flow profile. Use clearly fictional numbers."""

    gross_income: float
    living_cost: float
    fixed_costs: float = 0.0
    car_cost: float = 0.0
    extra_cashflow: float = 0.0
    cash: float = 0.0
    reserve_months: int = 6
    married: bool = False
    children: int = 0
    earners: int = 1
    home_value: float = 0.0
    property_appreciation: float = 0.0
    property_tax_rate: float = 0.0
    maintenance_rate: float = 0.0
    mortgage: float = 0.0  # amount borrowed against the home and invested
    mortgage_rate: float = 0.0
    retirement_year: int | None = None  # first simulated year on reduced salary
    phase_down_years: int = 0
    salary_after_retirement: float = 0.0  # fraction of salary kept after retirement
    public_pension: float = 0.0
    private_pension: float = 0.0
    invest_share: float = 1.0  # share of surplus above the reserve that is invested
    starting_balances: dict[str, float] = field(default_factory=dict)
    cap_used: dict[str, float] = field(default_factory=dict)  # lifetime caps already used
    planned_contributions: dict[str, float] = field(default_factory=dict)

    @property
    def annual_base_spend(self) -> float:
        return self.living_cost + self.fixed_costs + self.car_cost

    @property
    def reserve_target(self) -> float:
        return self.annual_base_spend / 12 * self.reserve_months


@dataclass(frozen=True)
class MarketAssumptions:
    """Expected nominal total return and income yield per account key."""

    returns: dict[str, float]
    income_yield: dict[str, float] = field(default_factory=dict)
    volatility: float = 0.0  # annual equity volatility for Monte Carlo
    bond_vol_ratio: float = 0.5  # bond shock = equity vol x this ratio


@dataclass(frozen=True)
class Plan:
    years: int
    weights: dict[str, float]  # target weights for `weighted` accounts
    glidepath_shift: float = 0.0  # max share of risky weight moved to bonds by the horizon
    bond_key: str = "bonds"
