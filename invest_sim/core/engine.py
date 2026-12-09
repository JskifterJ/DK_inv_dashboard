"""Country-agnostic household simulation engine, vectorised across Monte Carlo paths.

Each simulated year:

  1. Income: wages (with regime salary growth and an optional phase-down), pensions.
  2. Labour tax from the tax system; pre-tax pension contributions; interest on debt.
  3. Free cash flow -> liquid reserve. Surplus above the reserve target is invested.
  4. Allocation: `priority` accounts are filled up to their cap first, the rest goes
     to `weighted` accounts by glidepath-adjusted weights, `planned` accounts get
     their pre-tax contributions.
  5. Returns: expected return + regime shift + a shared equity shock (and a smaller
     bond shock); pension accounts earn a fixed credited rate.
  6. Investment tax per account, wealth tax and withholding from the tax system.
  7. Net worth, and net worth after the tax due if everything were cashed out.

Every quantity is a NumPy array of shape (n_paths,). A deterministic run is
simply n_paths=1 with zero volatility, so the same code serves both.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invest_sim.core.allocation import glidepath_weights, normalize_weights
from invest_sim.core.models import AccountSpec, Household, MarketAssumptions, Plan, Regime
from invest_sim.tax.base import InvestmentInput, LabourInput, TaxSystem

Array = np.ndarray


@dataclass
class SimulationResult:
    years: int
    n_paths: int
    series: dict[str, Array]  # each (years, n_paths)
    regime_names: list[str]
    regime_index: Array  # (n_paths,)
    accounts: list[AccountSpec]
    currency: str

    def frame(self, path: int = 0) -> pd.DataFrame:
        df = pd.DataFrame({k: v[:, path] for k, v in self.series.items()})
        df.insert(0, "Year", np.arange(1, self.years + 1))
        return df

    def final(self, key: str) -> Array:
        return self.series[key][-1]

    def percentiles(self, key: str, qs: tuple[int, ...] = (10, 50, 90)) -> pd.DataFrame:
        data = np.percentile(self.series[key], qs, axis=1)
        df = pd.DataFrame({f"P{q}": data[i] for i, q in enumerate(qs)})
        df.insert(0, "Year", np.arange(1, self.years + 1))
        return df


def salary_factor(year: int, h: Household) -> float:
    """Share of full salary earned in `year`, with a linear phase-down before retirement."""
    if h.retirement_year is None:
        return 1.0
    retire = max(1, int(h.retirement_year))
    after = min(1.0, max(0.0, h.salary_after_retirement))
    if year >= retire:
        return after
    phase = max(0, int(h.phase_down_years))
    start = max(1, retire - phase)
    if phase > 0 and year >= start:
        progress = (year - start + 1) / (retire - start + 1)
        return 1.0 + (after - 1.0) * progress
    return 1.0


def _regime_arrays(
    regimes: Regime | dict[str, Regime], probs: dict[str, float] | None, n: int, rng: np.random.Generator
) -> tuple[list[str], Array, dict[str, Array]]:
    if isinstance(regimes, Regime):
        names, idx = [regimes.name], np.zeros(n, dtype=int)
        table = [regimes]
    else:
        names = list(regimes)
        table = [regimes[k] for k in names]
        p = np.array([max(0.0, (probs or {}).get(k, 1.0)) for k in names], dtype=float)
        p = p / p.sum() if p.sum() > 0 else np.full(len(names), 1 / len(names))
        idx = rng.choice(len(names), size=n, p=p)
    fields = ("salary_growth", "inflation", "return_shift", "rate_shift", "house_shift", "vol_multiplier")
    arrays = {f: np.array([getattr(r, f) for r in table])[idx] for f in fields}
    return names, idx, arrays


def simulate(
    household: Household,
    plan: Plan,
    market: MarketAssumptions,
    tax: TaxSystem,
    regimes: Regime | dict[str, Regime],
    regime_probs: dict[str, float] | None = None,
    n_paths: int = 1,
    seed: int = 0,
) -> SimulationResult:
    h, n = household, int(n_paths)
    rng = np.random.default_rng(seed)
    names, regime_idx, reg = _regime_arrays(regimes, regime_probs, n, rng)
    accounts = tax.accounts(h)
    keys = [a.key for a in accounts]
    priority = [a for a in accounts if a.funding == "priority"]
    weighted = [a.key for a in accounts if a.funding == "weighted"]
    state = tax.new_state(n)

    def zeros() -> Array:
        return np.zeros(n)

    bal = {k: np.full(n, float(h.starting_balances.get(k, 0.0))) for k in keys}
    basis = {k: v.copy() for k, v in bal.items()}
    cap_used = {a.key: np.maximum(np.full(n, float(h.cap_used.get(a.key, 0.0))), bal[a.key]) for a in priority}

    def allocate(amount: Array, weights: dict[str, float]) -> None:
        remaining = np.maximum(amount, 0.0)
        for a in priority:
            cap = a.cap_lifetime if a.cap_lifetime is not None else np.inf
            top = np.minimum(remaining, np.maximum(cap - cap_used[a.key], 0.0))
            bal[a.key] += top
            basis[a.key] += top
            cap_used[a.key] += top
            remaining = remaining - top
        w = normalize_weights({k: weights.get(k, 0.0) for k in weighted})
        for k, wk in w.items():
            bal[k] += remaining * wk
            basis[k] += remaining * wk

    reserve_target = h.reserve_target
    reserve = np.full(n, min(h.cash, reserve_target))
    allocate(np.full(n, max(0.0, h.cash - reserve_target) + h.mortgage), plan.weights)

    salary = np.full(n, float(h.gross_income))
    spend = np.full(n, float(h.annual_base_spend))
    prop = np.full(n, float(h.home_value))
    price_index = np.ones(n)
    refund = zeros()
    debt = np.full(n, float(h.mortgage))
    years = int(plan.years)
    rec: dict[str, list[Array]] = {}

    def put(name: str, value: Array) -> None:
        rec.setdefault(name, []).append(np.asarray(value, dtype=float).copy())

    for year in range(1, years + 1):
        if year > 1:
            salary = salary * (1 + reg["salary_growth"])
            spend = spend * (1 + reg["inflation"])
        price_index = price_index * (1 + reg["inflation"])
        wage = salary * salary_factor(year, h)
        retired = h.retirement_year is not None and year >= h.retirement_year
        pension = np.full(n, (h.public_pension + h.private_pension) if retired else 0.0)
        prop = prop * (1 + h.property_appreciation + reg["house_shift"])
        prop_costs = prop * (h.property_tax_rate + h.maintenance_rate)
        interest = debt * np.maximum(h.mortgage_rate + reg["rate_shift"], 0.0)

        planned = tax.planned_contributions(h, wage, state)
        pretax = sum(planned.values(), zeros())
        lab = tax.labour_tax(LabourInput(h, wage, pension, pretax, interest))
        fcf = wage + pension + h.extra_cashflow + refund - lab.total - pretax - interest - spend - prop_costs

        reserve = reserve + fcf
        surplus = np.maximum(reserve - reserve_target, 0.0)
        invest = surplus * min(1.0, max(0.0, h.invest_share))
        reserve = reserve - invest

        weights = glidepath_weights(plan.weights, year, years, plan.glidepath_shift, accounts, plan.bond_key)
        allocate(invest, weights)
        for k, amt in planned.items():
            bal[k] += amt
            basis[k] += amt

        vol = market.volatility * reg["vol_multiplier"]
        if market.volatility > 0:
            z_eq, z_bond = rng.standard_normal((2, n))
        else:
            z_eq = z_bond = zeros()
        gains, income = {}, {}
        for a in accounts:
            base = market.returns.get(a.key, 0.0)
            if a.asset_class == "equity":
                r = base + reg["return_shift"] + z_eq * vol
            elif a.asset_class == "bond":
                r = base + z_bond * vol * market.bond_vol_ratio
            else:
                r = np.full(n, base)
            r = np.maximum(r, -0.95)
            gains[a.key] = bal[a.key] * r
            income[a.key] = bal[a.key] * market.income_yield.get(a.key, 0.0)

        itax = tax.investment_tax(
            InvestmentInput(h, {k: v.copy() for k, v in bal.items()}, gains, income, lab, reserve, prop, debt),
            state,
        )
        for k in keys:
            t = itax.per_account.get(k, zeros())
            bal[k] += gains[k] - t
            basis[k] += np.maximum(income[k] - t, 0.0)
            put(f"Tax: {k}", t)
        if "taxable_equity" in bal:
            bal["taxable_equity"] -= itax.withheld
        reserve = reserve - itax.wealth_tax
        refund = itax.withheld

        latent = tax.liquidation_tax(bal, basis, h)
        portfolio = sum(bal.values(), zeros())
        net_worth = portfolio + prop - debt + reserve + refund

        put("Gross Labour Income", wage)
        put("Pension Income", pension)
        put("Income Tax", lab.income_tax)
        put("Social Contributions", lab.social)
        put("Pre-tax Contributions", pretax)
        put("Interest Paid", interest)
        put("Interest Relief", lab.interest_relief)
        put("Living Costs", spend)
        put("Property Costs", prop_costs)
        put("Free Cash Flow", fcf)
        put("Yearly Investment", invest)
        put("Reserve", reserve)
        put("Investment Tax", sum(itax.per_account.values(), zeros()))
        put("Wealth Tax", itax.wealth_tax)
        put("Withholding Receivable", refund)
        put("Portfolio Value", portfolio)
        put("Property Value", prop)
        put("Latent Tax", latent)
        put("Net Worth", net_worth)
        put("Net Worth After Tax", net_worth - latent)
        put("Price Index", price_index)
        put("Bond Weight", np.full(n, weights.get(plan.bond_key, 0.0)))
        for k in keys:
            put(f"Balance: {k}", bal[k])

    series = {k: np.vstack(v) for k, v in rec.items()}
    return SimulationResult(years, n, series, names, regime_idx, accounts, tax.currency)


@dataclass
class MonteCarloSummary:
    prob_hit_target: float
    p5: float
    p50: float
    p95: float
    mean_shortfall_years: float
    fan: pd.DataFrame
    regime_share: dict[str, float]


def summarise_monte_carlo(result: SimulationResult, target: float, key: str = "Net Worth") -> MonteCarloSummary:
    final = result.final(key)
    shortfall = (result.series["Free Cash Flow"] < 0).sum(axis=0)
    counts = np.bincount(result.regime_index, minlength=len(result.regime_names)) / result.n_paths
    return MonteCarloSummary(
        prob_hit_target=float((final >= target).mean()),
        p5=float(np.percentile(final, 5)),
        p50=float(np.percentile(final, 50)),
        p95=float(np.percentile(final, 95)),
        mean_shortfall_years=float(shortfall.mean()),
        fan=result.percentiles(key, (5, 10, 50, 90, 95)),
        regime_share=dict(zip(result.regime_names, counts.tolist(), strict=True)),
    )
