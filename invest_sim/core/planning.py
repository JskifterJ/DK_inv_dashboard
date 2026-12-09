"""Decision helpers built on top of the engine: sanity checks, leverage and
debt-vs-invest comparisons, a cash counterfactual and a concrete funding plan."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from invest_sim.core.allocation import normalize_weights
from invest_sim.core.models import Household
from invest_sim.tax.base import TaxSystem


def assumptions_check(
    h: Household,
    effective_rate: float,
    returns: dict[str, float],
    ltv: float,
    mortgage_rate: float,
    typical: tuple[float, float],
) -> tuple[int, list[str]]:
    """Score 0-100 and warnings for assumptions that look unrealistic."""
    score, warnings = 100, []
    if h.gross_income * (1 - effective_rate) < h.annual_base_spend:
        warnings.append("After-tax income does not cover baseline spending.")
        score -= 20
    if returns and max(returns.values()) > 0.12:
        warnings.append("At least one return assumption is above 12 % a year: optimistic.")
        score -= 12
    equity = [v for k, v in returns.items() if k not in ("bonds", "pillar2")]
    if "bonds" in returns and equity and returns["bonds"] > min(equity):
        warnings.append("Bonds are assumed to beat an equity bucket: check the inputs.")
        score -= 8
    if ltv >= 0.70 and mortgage_rate >= 0.05:
        warnings.append("High loan-to-value combined with a high rate raises refinancing risk.")
        score -= 12
    lo, hi = typical
    if not lo <= effective_rate <= hi:
        warnings.append(f"Effective income tax {effective_rate:.0%} is outside the usual {lo:.0%}-{hi:.0%} range.")
        score -= 8
    return max(0, score), warnings


@dataclass
class LeverageView:
    post_tax_return: float
    net_rate: float
    spread: float
    guidance: str
    level: str  # "bad" | "caution" | "ok"


def leverage_guidance(
    tax: TaxSystem, h: Household, account: str, gross_return: float, rate: float, amount: float
) -> LeverageView:
    """Compare the post-tax return of the target account with the after-deduction borrowing cost."""
    post = tax.post_tax_return(account, gross_return, h, max(amount, 100_000))
    net = tax.net_interest_rate(rate, amount, h)
    spread = post - net
    if spread <= 0:
        return LeverageView(
            post, net, spread, "Not advisable under these assumptions: negative post-tax spread.", "bad"
        )
    if spread < 0.015:
        return LeverageView(post, net, spread, "Thin spread: only cautious leverage (LTV up to about 30 %).", "caution")
    if spread < 0.03:
        return LeverageView(
            post, net, spread, "Moderate leverage (LTV 30-50 %) can be considered, with stress tests.", "ok"
        )
    return LeverageView(post, net, spread, "Healthy post-tax spread; higher leverage needs a solid cash reserve.", "ok")


def invest_vs_prepay(annual_amount: float, years: int, portfolio_return: float, net_debt_rate: float) -> dict:
    """Future value of investing a yearly surplus vs using it to pay down debt."""

    def fv(rate: float) -> float:
        return annual_amount * years if rate <= 0 else annual_amount * ((1 + rate) ** years - 1) / rate

    invest, prepay = fv(portfolio_return), fv(net_debt_rate)
    return {
        "invest_fv": invest,
        "prepay_fv": prepay,
        "spread": portfolio_return - net_debt_rate,
        "recommendation": "Invest the surplus" if invest >= prepay else "Pay down debt",
        "value_delta": invest - prepay,
    }


def cash_counterfactual(
    years: int, initial_cash: float, free_cash_flow: np.ndarray, cash_rate: float, inflation: float
) -> pd.DataFrame:
    """What the household would hold if it never invested: cash plus savings, earning `cash_rate`."""
    nominal, index, rows = max(0.0, initial_cash), 1.0, []
    for year in range(1, years + 1):
        cf = float(free_cash_flow[year - 1]) if year - 1 < len(free_cash_flow) else 0.0
        nominal = max(0.0, nominal + cf) * (1 + cash_rate)
        index *= 1 + inflation
        rows.append({"Year": year, "Cash Nominal": nominal, "Cash Real": nominal / index})
    return pd.DataFrame(rows)


def funding_plan(
    tax: TaxSystem, h: Household, weights: dict[str, float], annual_capacity: float, cap_room: dict[str, float]
) -> pd.DataFrame:
    """Now-amounts and monthly transfers per account, priority accounts first."""
    investable_now = max(0.0, h.cash - h.reserve_target)
    monthly = max(0.0, annual_capacity) / 12
    rows = [
        {
            "Action": "Keep liquid reserve",
            "Now": min(h.cash, h.reserve_target),
            "Monthly": 0.0,
            "Why": f"{h.reserve_months} months of baseline spending",
        }
    ]
    remaining_now, remaining_month = investable_now, monthly
    accounts = tax.accounts(h)
    for a in accounts:
        if a.funding == "priority":
            room = max(0.0, cap_room.get(a.key, 0.0))
            now = min(remaining_now, room)
            month = min(remaining_month, max(0.0, room - now) / 12)
            rows.append({"Action": f"Fill {a.label}", "Now": now, "Monthly": month, "Why": "Lowest tax drag, capped"})
            remaining_now -= now
            remaining_month -= month
        elif a.funding == "planned":
            amt = tax.planned_contributions(h, np.array([h.gross_income]), tax.new_state(1)).get(a.key, np.zeros(1))[0]
            rows.append(
                {
                    "Action": f"Contribute to {a.label}",
                    "Now": 0.0,
                    "Monthly": amt / 12,
                    "Why": "Pre-tax, deducted from taxable income",
                }
            )
    labels = {a.key: a.label for a in accounts}
    for key, w in normalize_weights({k: v for k, v in weights.items() if k in labels}).items():
        if w > 0:
            rows.append(
                {
                    "Action": f"Invest in {labels[key]}",
                    "Now": remaining_now * w,
                    "Monthly": remaining_month * w,
                    "Why": "Target allocation",
                }
            )
    return pd.DataFrame(rows)


def holding_fit_score(
    outside_capital: float,
    income: float,
    cap_full: bool,
    architecture: str,
    unlisted: bool,
    succession: bool,
    cap_thresholds=(400_000, 1_000_000),
    income_thresholds=(800_000, 1_200_000),
) -> tuple[int, list[str]]:
    """Indicator (0-100) of how relevant a Danish holding company is for this household."""
    score, factors = 0, []
    if outside_capital >= cap_thresholds[1]:
        score, factors = score + 35, factors + ["Large investable capital outside ASK (+35)"]
    elif outside_capital >= cap_thresholds[0]:
        score, factors = score + 20, factors + ["Moderate investable capital outside ASK (+20)"]
    else:
        score, factors = score + 5, factors + ["Limited investable capital outside ASK (+5)"]
    if income >= income_thresholds[1]:
        score, factors = score + 25, factors + ["High household income (+25)"]
    elif income >= income_thresholds[0]:
        score, factors = score + 15, factors + ["Upper-middle household income (+15)"]
    else:
        score, factors = score + 5, factors + ["Lower household income (+5)"]
    if cap_full:
        score, factors = score + 10, factors + ["ASK is full (+10)"]
    if architecture in ("Holding ApS", "Hybrid"):
        score, factors = score + 10, factors + ["Chosen architecture already includes a company (+10)"]
    if unlisted:
        score, factors = score + 15, factors + ["Plans to invest in unlisted shares (+15)"]
    if succession:
        score, factors = score + 15, factors + ["Family succession planning (+15)"]
    return score, factors
