"""Portfolio weights: normalisation and the risk-tolerance glidepath."""

from __future__ import annotations

from invest_sim.core.models import AccountSpec


def normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    """Scale non-negative weights to sum to 1 (equal weights if all are zero)."""
    clean = {k: max(0.0, float(v)) for k, v in weights.items()}
    total = sum(clean.values())
    if not clean:
        return {}
    if total <= 0:
        return {k: 1.0 / len(clean) for k in clean}
    return {k: v / total for k, v in clean.items()}


def glidepath_shift_from_risk(risk_comfort: int, enabled: bool = True, max_shift: float = 0.60) -> float:
    """Map risk comfort 1 (low) to 10 (high) onto the share of risky weight moved to bonds.

    Comfort 1 moves 60 % of the risky allocation into bonds by the horizon; comfort 10 moves 6 %.
    """
    if not enabled:
        return 0.0
    comfort = min(10, max(1, int(risk_comfort)))
    return (11 - comfort) / 10 * max_shift


def glidepath_weights(
    weights: dict[str, float],
    year: int,
    years: int,
    max_shift: float,
    accounts: list[AccountSpec],
    bond_key: str = "bonds",
) -> dict[str, float]:
    """Linearly move `max_shift` of the equity weight into `bond_key` from year 1 to the horizon."""
    w = normalize_weights(weights)
    if years <= 1 or max_shift <= 0 or bond_key not in w:
        return w
    progress = min(1.0, max(0.0, (year - 1) / (years - 1)))
    shift = max_shift * progress
    risky = {a.key for a in accounts if a.asset_class == "equity"}
    moved = sum(v * shift for k, v in w.items() if k in risky)
    out = {k: (v * (1 - shift) if k in risky else v) for k, v in w.items()}
    out[bond_key] += moved
    return normalize_weights(out)
