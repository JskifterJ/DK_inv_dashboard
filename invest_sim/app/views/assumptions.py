"""Assumptions: every tax parameter in use, with its source and verification status."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from invest_sim.app.profile import Profile


def _flatten(prefix: str, value, out: list) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            _flatten(f"{prefix}.{k}" if prefix else k, v, out)
    elif isinstance(value, list) and value and isinstance(value[0], list):
        out.append((prefix, f"{len(value)} knots, top {value[-1][0]:,.0f} -> {value[-1][1]:,.2f}"))
    else:
        out.append((prefix, value))


def render(profile: Profile) -> None:
    p = profile.tax.p
    st.header("Assumptions and sources")
    st.caption(
        f"Tax parameters are versioned YAML in `invest_sim/config/`, loaded and validated with pydantic. "
        f"This run uses tax year {p.year}. Educational model, not tax advice."
    )
    data = p.model_dump(exclude={"sources"})
    rows: list = []
    _flatten("", data, rows)
    src = p.sources
    table = []
    for key, value in rows:
        section = key.split(".")[0]
        s = src.get(section) or src.get(key)
        table.append(
            {
                "Parameter": key,
                "Value": str(value),
                "Verified": "yes" if s and s.verified else "estimate",
                "Source": s.url if s else "",
            }
        )
    st.dataframe(
        pd.DataFrame(table),
        hide_index=True,
        width="stretch",
        column_config={"Source": st.column_config.LinkColumn("Source")},
    )
    st.subheader("Source notes")
    for name, s in src.items():
        st.markdown(f"- **{name}** ({'verified' if s.verified else 'estimate'}): {s.note}")
