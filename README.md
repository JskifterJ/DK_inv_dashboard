# Household investment simulator (Denmark and Switzerland)

A Python tool that follows one household's money from gross salary through income tax,
social contributions and spending to free cash flow. It then allocates that cash across
tax-advantaged and taxable accounts and projects net worth, before and after the tax due
on liquidation. One country-agnostic engine runs the cash-flow model, the risk-tolerance
glidepath, macro regimes and a vectorised Monte Carlo. Each country plugs in a tax system:
**Denmark** (2026: share-income tax, ASK at 17 %, holding company at 22 %) and
**Switzerland** (2026, Canton Vaud: federal, cantonal and communal income tax, wealth tax,
pillar 3a and pillar 2, 35 % withholding tax). Tax parameters live in versioned YAML with a
cited source for each figure. A Streamlit app puts both countries behind one switch.

> Educational decision tool, not tax, legal or investment advice. The tax models are
> simplified; see [Modelling assumptions and limits](#modelling-assumptions-and-limits).

## Architecture

```mermaid
flowchart LR
    subgraph config["invest_sim/config (versioned YAML)"]
        DKY[dk_2026.yaml]
        CHY[ch_vd_2026.yaml]
        RG[regimes.yaml]
    end
    subgraph tax["invest_sim/tax"]
        P[params.py<br/>pydantic validation]
        B[base.py<br/>TaxSystem interface]
        DK[dk.py<br/>DanishTax]
        CH[ch.py<br/>SwissTax]
        S[schedule.py<br/>piecewise-linear scales]
    end
    subgraph core["invest_sim/core"]
        M[models.py<br/>typed dataclasses]
        E[engine.py<br/>simulate: vectorised over paths]
        A[allocation.py<br/>weights + glidepath]
        PL[planning.py<br/>checks, leverage, plan]
    end
    subgraph data["invest_sim/data"]
        PS[prices.py<br/>fetch -> parquet cache -> sample]
        IL[illiquid.py]
    end
    UI[invest_sim/app<br/>Streamlit views]

    DKY --> P --> DK
    CHY --> P --> CH
    S --> CH
    DK -. implements .-> B
    CH -. implements .-> B
    RG --> E
    M --> E
    A --> E
    B --> E
    E --> PL
    E --> UI
    PL --> UI
    PS --> UI
    IL --> UI
```

```
invest_sim/
  config/          dk_2026.yaml, ch_vd_2026.yaml, regimes.yaml   (parameters + sources)
  core/            models.py, engine.py, allocation.py, regimes.py, planning.py
  tax/             base.py (interface), dk.py, ch.py, schedule.py, params.py
  data/            prices.py (cache + fallback), illiquid.py, sample/prices_monthly.csv
  app/             main.py, profile.py (sidebar), charts.py, widgets.py, views/*.py
tests/             tax worked examples, engine invariants, data layer, app smoke test
scripts/           make_sample_data.py (regenerates the synthetic offline sample)
app.py             entry point for `streamlit run app.py`
```

### The tax interface

The engine knows nothing about Denmark or Switzerland. Once per simulated year it asks
the tax system:

| Method | Returns |
|---|---|
| `accounts(household)` | the account buckets: `priority` (filled first up to a cap, e.g. ASK), `weighted` (by target weights), `planned` (pre-tax contributions, e.g. pillar 3a and pillar 2) |
| `planned_contributions(...)` | this year's pre-tax contributions per planned account |
| `labour_tax(...)` | income tax, social contributions and the value of interest deductions |
| `investment_tax(...)` | tax per account on this year's return, wealth tax, and withholding refunded next year |
| `liquidation_tax(...)` | tax due if everything were cashed out: deferred gains, pension lump sums |

Every argument and return value is a NumPy array with one element per Monte Carlo path,
so a deterministic run (one path, zero volatility) and 10,000 stochastic paths go through
the same code. On a laptop, 2,000 paths over 20 years take about 30 ms.

## Data flow

1. **Profile (sidebar):** country, household, cash and account settings become a frozen
   `Household` and a configured `TaxSystem`. The tax system loads its YAML through pydantic,
   which rejects unknown keys and sections without a source.
2. **Simulator:** spending, housing, leverage, glidepath, weights and expected returns
   become a `Plan` and `MarketAssumptions`. `simulate()` returns a `SimulationResult` with
   arrays of shape (years, paths) for every quantity: income, each tax, free cash flow,
   reserve, balance per account, latent tax, net worth.
3. **Monte Carlo:** the same inputs, with volatility, a seed and regime probabilities.
   Each path draws a regime (Base / Bull / Bear), then a yearly equity shock shared by all
   equity accounts and a smaller bond shock. The output is percentile fans, P(target) and
   a histogram.
4. **Portfolio:** positions are valued from price history. `PriceStore.history()` returns a
   fresh parquet cache if there is one, otherwise fetches from Yahoo Finance through
   `yfinance` (no API key), then falls back to a stale cache, then to a bundled sample.
   Every frame records its source. Risk statistics (CAGR, volatility, maximum drawdown)
   are computed from the same series, and the Monte Carlo tab shows the historical
   volatility of a reference index next to the input.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
streamlit run app.py
```

Set `INVEST_SIM_OFFLINE=1` to skip network fetches, and `INVEST_SIM_CACHE=/path` to move
the price cache (default `~/.cache/invest_sim`).

## Tests

```bash
pytest          # 53 tests, about 3 s
ruff check . && ruff format --check .
```

- `tests/test_tax_dk.py`, `tests/test_tax_ch.py`: worked examples computed by hand. Each
  docstring shows the calculation, for example the federal scale at CHF 100,000
  (`1,502.95 + 179 x 6.60 = 2,684.35`), the Vaud example printed in the official 2026 scale
  (`427,900 -> 56,160`) and a full Pully salary computation with social contributions,
  deductions and all three tax levels.
- `tests/test_engine.py`: accounting invariants (money is conserved with zero returns and
  tax; caps are respected; compounding matches the closed form), glidepath monotonicity,
  seeded Monte Carlo reproducibility, percentile ordering, zero-volatility paths equal to
  the deterministic run, regime sampling frequencies, and the one-year timing of the
  withholding refund.
- `tests/test_data_and_config.py`: parquet cache round trip, stale-cache and sample
  fallbacks (with an injected fetcher, no network), statistics, and config validation.
- `tests/test_app.py`: renders the whole Streamlit app for both countries offline with
  `streamlit.testing` and fails on any exception.

GitHub Actions (`.github/workflows/ci.yml`) runs ruff and pytest on Python 3.11 and 3.12.

## Modelling assumptions and limits

**Shared engine**
- Yearly time steps. The macro regime is drawn once per path and holds for the whole
  horizon, which is why the Monte Carlo distribution can be bimodal.
- Equity accounts share one shock per year (perfectly correlated); bonds get an
  independent shock at half the equity volatility. Returns are normal, floored at -95 %.
- The glidepath moves *new* money from equities to bonds; existing holdings are not
  rebalanced, since rebalancing would trigger tax in some accounts.
- Borrowing against the home is interest-only at a fixed amount. Pensions are not indexed.
- Net worth includes the cash reserve, the home and any withholding receivable, minus
  debt. "After tax" subtracts the tax due if everything were cashed out in the final
  year in one go.

**Denmark (2026)**
- Wage tax: AM-bidrag, bundskat + kommuneskat above the personal allowance, mellemskat,
  topskat and toptopskat, with the skatteloft. Couples with two earners are split evenly.
  The employment allowance, church tax and pension contributions are left out; a
  percentage-point adjustment covers them.
- Share income (27/42 %) is pooled across ETF mark-to-market gains and share dividends,
  with one threshold per household. Mark-to-market accounts carry losses forward.
- Holding ApS: 22 % on gains plus a yearly admin cost while it holds money; dividend tax
  when emptied. Bonds are taxed at 42 %, an upper bound for positive capital income.

**Switzerland (2026, Canton Vaud)**
- Federal tax from the Art. 36 DBG scale (single or married/parent tariff, CHF 263 credit
  per child). Cantonal and communal tax: Vaud base scale, rate set by the family quotient
  (1.0 / 1.8 / +0.5 per child), multiplied by the cantonal coefficient (155 % less the 5 %
  LRIPP cut) plus the communal coefficient (Pully 61 %, Lausanne 78.5 %, or user input).
  The cap on the family-quotient effect is not modelled.
- Deductions: AHV/IV/EO and ALV contributions, employee pillar-2 contributions, pillar 3a,
  pillar-2 buy-ins, flat professional expenses, the insurance or health-insurance flat
  deduction, married and child deductions, and private interest (capped at CHF 50,000).
  The Vaud family deduction, actual expenses and church tax are not modelled.
- No capital-gains tax on private wealth. The professional-securities-trader test (ESTV
  circular 36) is described in the app but not modelled.
- Dividends and interest are taxed as income at the household's marginal rate. The 35 %
  withholding on the Swiss share of dividends is deducted in the year and refunded the
  next year.
- Wealth tax is cantonal and communal only. Pillar 2 and 3a assets are exempt; the home
  counts at an estimated 70 % of market value (an estimate, flagged in the config).
  Imputed rental value and the Vaud tax shield are not modelled.
- Pension capital is taxed as one lump sum at 1/5 of the scale rates (federal and Vaud).
  Staggering withdrawals over several years, which lowers the rate, is not modelled. The
  three-year lock on buy-ins is noted, not enforced.
- The employee pillar-2 rate (default 7 %) and living-cost presets are estimates.

Every parameter and its source is listed in the app's **Assumptions** tab and in the YAML
files. Figures that could not be checked against an official source are marked
`verified: false`.

**Data.** The bundled `prices_monthly.csv` is **synthetic** (seeded geometric Brownian
motion from `scripts/make_sample_data.py`). It is not market data; it only keeps the app
and tests working offline.

## Built with

Python, NumPy, pandas, pydantic, Plotly, Streamlit, yfinance, pytest and ruff. Built with
Claude Code under J.'s direction.
