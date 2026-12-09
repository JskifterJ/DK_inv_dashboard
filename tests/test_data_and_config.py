"""Data layer (cache, fallback, statistics) and versioned config validation."""

import pandas as pd
import pytest
import yaml
from pydantic import ValidationError

from invest_sim.data.prices import PriceStore, load_sample, summary_stats
from invest_sim.tax.params import CONFIG_DIR, CHParams, load_ch, load_dk


def fake_prices(ticker, period, interval):
    return pd.DataFrame({"Date": pd.date_range("2020-01-01", periods=5, freq="MS"), "Close": [1, 2, 3, 4, 5.0]})


def failing(ticker, period, interval):
    raise ConnectionError("offline")


def test_cache_roundtrip(tmp_path):
    calls = []

    def counting(*args):
        calls.append(args)
        return fake_prices(*args)

    store = PriceStore(cache_dir=tmp_path, fetcher=counting)
    first = store.history("ABC")
    second = store.history("ABC")
    assert first.attrs["source"] == "live"
    assert second.attrs["source"] == "cache"
    assert len(calls) == 1
    pd.testing.assert_frame_equal(first, second, check_dtype=False)
    assert list(tmp_path.glob("*.parquet"))


def test_stale_cache_used_when_fetch_fails(tmp_path):
    PriceStore(cache_dir=tmp_path, fetcher=fake_prices).history("ABC")
    stale = PriceStore(cache_dir=tmp_path, fetcher=failing, max_age_hours=0).history("ABC")
    assert stale.attrs["source"] == "stale cache"
    assert len(stale) == 5


def test_falls_back_to_bundled_sample(tmp_path):
    df = PriceStore(cache_dir=tmp_path, fetcher=failing).history("CHSPI.SW")
    assert df.attrs["source"] == "bundled sample"
    assert len(df) == 120
    assert PriceStore(cache_dir=tmp_path, fetcher=failing).history("NOPE").attrs["source"] == "unavailable"


def test_sample_schema():
    s = load_sample()
    assert list(s.columns) == ["Date", "Close", "ticker"]
    assert (s["Close"] > 0).all()


def test_summary_stats():
    """Constant 1 %/month growth over 12 months: CAGR = 1.01^12 - 1, volatility 0, no drawdown.
    A 100 -> 50 -> 100 path has a -50 % maximum drawdown."""
    up = pd.DataFrame({"Close": [100 * 1.01**i for i in range(13)]})
    s = summary_stats(up)
    assert s["cagr"] == pytest.approx(1.01**12 - 1)
    assert s["volatility"] == pytest.approx(0, abs=1e-12)
    assert s["max_drawdown"] == 0
    assert summary_stats(pd.DataFrame({"Close": [100, 50, 100]}))["max_drawdown"] == pytest.approx(-0.5)


def test_configs_load_and_cite_sources():
    dk, ch = load_dk(2026), load_ch(2026, "vd")
    assert dk.ask.deposit_cap == 174_200
    assert ch.pillar3a.cap_with_pillar2 == 7_258
    assert ch.withholding_tax.rate == 0.35
    for params in (dk, ch):
        assert all(s.note for s in params.sources.values())
    assert not ch.sources["property_fiscal_value_ratio"].verified


def test_config_rejects_unknown_keys_and_missing_sources():
    raw = yaml.safe_load((CONFIG_DIR / "ch_vd_2026.yaml").read_text())
    with pytest.raises(ValidationError):
        CHParams(**(raw | {"typo_field": 1}))
    no_source = raw | {"sources": {k: v for k, v in raw["sources"].items() if k != "federal"}}
    with pytest.raises(ValidationError):
        CHParams(**no_source)


def test_missing_year_is_a_clear_error():
    with pytest.raises(FileNotFoundError):
        load_dk(1999)
