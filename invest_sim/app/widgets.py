"""Small Streamlit helpers: formatted number inputs and money formatting."""

from __future__ import annotations

import streamlit as st


def fmt_money(amount: float, currency: str) -> str:
    if amount != amount:  # NaN
        return "n/a"
    if abs(amount) >= 1_000_000:
        return f"{amount / 1_000_000:,.2f}M {currency}"
    return f"{amount:,.0f} {currency}"


def fmt_compact(amount: float) -> str:
    if abs(amount) >= 1_000_000:
        return f"{amount / 1_000_000:,.2f}M"
    return f"{amount / 1_000:,.0f}k" if abs(amount) >= 10_000 else f"{amount:,.0f}"


def fmt_pct(rate: float, decimals: int = 1) -> str:
    return f"{rate * 100:.{decimals}f} %"


def _parse(raw: str, lo: float, hi: float, step: float) -> float:
    cleaned = str(raw).replace(",", "").replace("'", "").replace(" ", "").strip()
    try:
        value = float(cleaned)
    except ValueError:
        value = lo
    if step > 1:
        value = round(value / step) * step
    return max(lo, min(hi, value))


def _normalise(key: str, lo: float, hi: float, step: float) -> None:
    st.session_state[key] = f"{_parse(st.session_state.get(key, '0'), lo, hi, step):,.0f}"


def money_input(
    label: str, key: str, value: float, lo: float = 0, hi: float = 1e9, step: float = 1_000, help: str | None = None
) -> float:
    """Text input that shows thousands separators and clamps to [lo, hi]."""
    if key not in st.session_state:
        st.session_state[key] = f"{max(lo, min(hi, value)):,.0f}"
    st.text_input(label, key=key, help=help, on_change=_normalise, args=(key, lo, hi, step))
    return _parse(st.session_state[key], lo, hi, step)


def pct_slider(
    label: str, lo: float, hi: float, value: float, step: float = 0.25, key: str | None = None, help: str | None = None
) -> float:
    """Slider in percent that returns a decimal."""
    return st.slider(label, lo, hi, value, step, key=key, help=help) / 100
