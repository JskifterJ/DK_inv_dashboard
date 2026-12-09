"""Generate the bundled offline sample: SYNTHETIC monthly prices, fixed seed.

These are not market data. They give the app and the tests a reproducible
fallback when there is no network. Drift and volatility are rough, rounded
long-run figures for each asset type, chosen for plausibility only.

    python scripts/make_sample_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "invest_sim" / "data" / "sample" / "prices_monthly.csv"

# ticker: (start price, annual drift, annual volatility)
SPECS = {
    "EUNL.DE": (40.0, 0.08, 0.15),
    "SXR8.DE": (180.0, 0.10, 0.16),
    "VWCE.DE": (60.0, 0.08, 0.15),
    "NOVO-B.CO": (300.0, 0.12, 0.28),
    "DSV.CO": (500.0, 0.12, 0.27),
    "MSFT": (50.0, 0.15, 0.25),
    "CHSPI.SW": (90.0, 0.06, 0.13),
    "CSSMI.SW": (85.0, 0.05, 0.13),
    "VWRL.SW": (70.0, 0.07, 0.15),
    "NESN.SW": (75.0, 0.05, 0.16),
    "NOVN.SW": (80.0, 0.05, 0.18),
}


def main() -> None:
    rng = np.random.default_rng(2026)
    dates = pd.date_range("2016-01-01", "2025-12-01", freq="MS")
    rows = []
    for ticker, (p0, mu, sigma) in SPECS.items():
        steps = rng.normal((mu - 0.5 * sigma**2) / 12, sigma / np.sqrt(12), len(dates) - 1)
        prices = p0 * np.exp(np.concatenate([[0.0], np.cumsum(steps)]))
        rows.append(pd.DataFrame({"Date": dates, "Close": prices.round(4), "ticker": ticker}))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(rows).to_csv(OUT, index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
