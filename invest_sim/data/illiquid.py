"""Value proxies for illiquid assets (property, private equity, collectibles).

These are compounding estimates, not valuations. They exist so that the net-worth
view can include assets without a market price.
"""

from __future__ import annotations

from datetime import date

PROPERTY_APPRECIATION = {
    "DK": {"Copenhagen apartment": 0.055, "Copenhagen house": 0.045, "Provincial house": 0.025, "Summer house": 0.035},
    "CH": {"Lake Geneva apartment": 0.035, "Lake Geneva house": 0.035, "Other Vaud property": 0.025},
}
ALTERNATIVE_APPRECIATION = {"watch": 0.07, "classic_car": 0.06, "art": 0.05, "wine": 0.08}


def _years_since(year: int, today: date | None = None) -> int:
    return max(0, (today or date.today()).year - int(year))


def estimate_property_value(purchase_price: float, purchase_year: int, rate: float, today: date | None = None) -> dict:
    years = _years_since(purchase_year, today)
    value = purchase_price * (1 + rate) ** years
    return {"value": value, "gain": value - purchase_price, "years": years, "rate": rate}


def estimate_private_equity_value(
    investment: float, year: int, net_irr: float = 0.12, fee: float = 0.02, today: date | None = None
) -> dict:
    years = _years_since(year, today)
    nav = investment * (1 + net_irr - fee) ** years
    return {"nav": nav, "gain": nav - investment, "years": years, "rate": net_irr - fee}


def estimate_alternative_value(
    purchase_price: float, year: int, asset_class: str = "watch", today: date | None = None
) -> dict:
    rate = ALTERNATIVE_APPRECIATION.get(asset_class, 0.05)
    years = _years_since(year, today)
    value = purchase_price * (1 + rate) ** years
    return {"value": value, "gain": value - purchase_price, "years": years, "rate": rate}
