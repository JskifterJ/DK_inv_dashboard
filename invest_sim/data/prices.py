"""Price-history data layer: fetch, cache locally as parquet, fall back to a bundled sample.

Order of preference for `PriceStore.history(ticker)`:

  1. fresh local cache (parquet, younger than `max_age_hours`)
  2. live fetch through the injected fetcher (yfinance by default, no API key)
  3. stale local cache, if a fetch fails
  4. the bundled synthetic sample in `invest_sim/data/sample/`, if the ticker is there

Every frame has the same schema: Date (datetime64), Close (float), ticker (str),
plus a `source` attribute saying where it came from. The fetcher is injectable,
so tests never touch the network.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

SAMPLE_PATH = Path(__file__).resolve().parent / "sample" / "prices_monthly.csv"
DEFAULT_CACHE = Path(os.environ.get("INVEST_SIM_CACHE", Path.home() / ".cache" / "invest_sim"))
OFFLINE = os.environ.get("INVEST_SIM_OFFLINE") == "1"  # skip live fetches (tests, air-gapped use)
COLUMNS = ["Date", "Close", "ticker"]

Fetcher = Callable[[str, str, str], pd.DataFrame]

# Approximate fallback FX rates (units of quote currency per 1 unit of foreign currency).
FX_FALLBACK = {
    "DKK": {"DKK": 1.0, "EUR": 7.46, "USD": 6.90, "GBP": 8.75, "SEK": 0.63, "NOK": 0.63, "CHF": 7.70},
    "CHF": {"CHF": 1.0, "EUR": 0.94, "USD": 0.88, "GBP": 1.12, "DKK": 0.13, "SEK": 0.083, "NOK": 0.082},
}

POPULAR_TICKERS = {
    "DK": {
        "EUNL.DE": "iShares Core MSCI World (EUR)",
        "SXR8.DE": "iShares Core S&P 500 (EUR)",
        "VWCE.DE": "Vanguard FTSE All-World (EUR)",
        "NOVO-B.CO": "Novo Nordisk B",
        "DSV.CO": "DSV",
        "MSFT": "Microsoft",
    },
    "CH": {
        "CHSPI.SW": "iShares Core SPI (CHF)",
        "CSSMI.SW": "iShares SMI (CHF)",
        "VWRL.SW": "Vanguard FTSE All-World (CHF line)",
        "NESN.SW": "Nestle",
        "NOVN.SW": "Novartis",
        "MSFT": "Microsoft",
    },
}


def yfinance_fetcher(ticker: str, period: str, interval: str) -> pd.DataFrame:
    import yfinance as yf  # imported lazily: optional at test time

    raw = yf.download(ticker, period=period, interval=interval, progress=False, auto_adjust=True)
    if raw is None or raw.empty:
        raise ValueError(f"no data for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    df = raw.reset_index().rename(columns={"Datetime": "Date"})
    return pd.DataFrame({"Date": pd.to_datetime(df["Date"]).dt.tz_localize(None), "Close": df["Close"].astype(float)})


def load_sample() -> pd.DataFrame:
    df = pd.read_csv(SAMPLE_PATH, parse_dates=["Date"])
    return df[COLUMNS]


def _normalise(df: pd.DataFrame, ticker: str) -> pd.DataFrame:
    out = df[["Date", "Close"]].dropna().copy()
    out["Date"] = pd.to_datetime(out["Date"])
    out["ticker"] = ticker
    return out.sort_values("Date").reset_index(drop=True)


@dataclass
class PriceStore:
    cache_dir: Path = DEFAULT_CACHE
    fetcher: Fetcher | None = yfinance_fetcher
    max_age_hours: float = 24.0

    def _path(self, ticker: str, period: str, interval: str) -> Path:
        safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in ticker)
        return Path(self.cache_dir) / f"{safe}_{period}_{interval}.parquet"

    def history(self, ticker: str, period: str = "10y", interval: str = "1mo") -> pd.DataFrame:
        path = self._path(ticker, period, interval)
        if path.exists() and (time.time() - path.stat().st_mtime) < self.max_age_hours * 3600:
            return _tag(pd.read_parquet(path), "cache")
        if self.fetcher is not None and not (OFFLINE and self.fetcher is yfinance_fetcher):
            try:
                df = _normalise(self.fetcher(ticker, period, interval), ticker)
                if not df.empty:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    df.to_parquet(path, index=False)
                    return _tag(df, "live")
            except Exception:
                pass
        if path.exists():
            return _tag(pd.read_parquet(path), "stale cache")
        sample = load_sample()
        sample = sample[sample["ticker"] == ticker].reset_index(drop=True)
        return _tag(sample, "bundled sample" if not sample.empty else "unavailable")

    def last_price(self, ticker: str) -> tuple[float, str]:
        df = self.history(ticker, period="1y", interval="1d")
        if df.empty:
            df = self.history(ticker)
        return (float(df["Close"].iloc[-1]), df.attrs["source"]) if not df.empty else (float("nan"), "unavailable")

    def fx_rate(self, currency: str, quote: str) -> float:
        if currency == quote:
            return 1.0
        df = self.history(f"{currency}{quote}=X", period="1mo", interval="1d")
        if not df.empty and df.attrs["source"] != "bundled sample":
            return float(df["Close"].iloc[-1])
        return FX_FALLBACK.get(quote, {}).get(currency, float("nan"))


def _tag(df: pd.DataFrame, source: str) -> pd.DataFrame:
    df = df.copy()
    df.attrs["source"] = source
    return df


def summary_stats(prices: pd.DataFrame, periods_per_year: int = 12) -> dict[str, float]:
    """CAGR, annualised volatility and maximum drawdown of a Close series."""
    close = prices["Close"].astype(float).to_numpy()
    if len(close) < 3:
        return {"cagr": float("nan"), "volatility": float("nan"), "max_drawdown": float("nan"), "years": 0.0}
    rets = close[1:] / close[:-1] - 1
    years = (len(close) - 1) / periods_per_year
    cagr = (close[-1] / close[0]) ** (1 / years) - 1
    vol = float(np.std(rets, ddof=1) * np.sqrt(periods_per_year))
    peak = np.maximum.accumulate(close)
    mdd = float((close / peak - 1).min())
    return {"cagr": float(cagr), "volatility": vol, "max_drawdown": mdd, "years": years}
