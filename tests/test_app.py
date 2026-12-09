"""Smoke test: the Streamlit app runs end to end for both countries without exceptions (offline)."""

import os
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture(autouse=True)
def offline(tmp_path, monkeypatch):
    monkeypatch.setenv("INVEST_SIM_OFFLINE", "1")
    monkeypatch.setenv("INVEST_SIM_CACHE", str(tmp_path))
    import invest_sim.data.prices as prices

    monkeypatch.setattr(prices, "OFFLINE", True)
    import invest_sim.app.views.portfolio as portfolio

    monkeypatch.setattr(portfolio, "OFFLINE", True)
    assert os.environ["INVEST_SIM_OFFLINE"] == "1"


@pytest.mark.parametrize("country", ["Denmark", "Switzerland"])
def test_app_renders(country):
    at = AppTest.from_file(APP, default_timeout=120)
    at.session_state["country"] = country
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    labels = [m.label for m in at.metric]
    assert "Tax + social on wages" in labels
    assert "P(reach target)" in labels
