"""Macro regimes (Base / Bull / Bear) loaded from config."""

from __future__ import annotations

from functools import lru_cache

import yaml

from invest_sim.core.models import Regime
from invest_sim.tax.params import CONFIG_DIR


@lru_cache
def load_regimes() -> dict[str, Regime]:
    raw = yaml.safe_load((CONFIG_DIR / "regimes.yaml").read_text(encoding="utf-8"))
    return {name: Regime(name=name, **vals) for name, vals in raw.items()}
