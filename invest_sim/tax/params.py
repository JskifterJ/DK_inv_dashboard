"""Load and validate versioned tax parameters from `invest_sim/config/*.yaml`."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, model_validator

CONFIG_DIR = Path(__file__).resolve().parent.parent / "config"


class Source(BaseModel):
    url: str
    verified: bool
    note: str


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ── Denmark ──────────────────────────────────────────────────────────────
class DKShareIncome(_Strict):
    low_rate: float
    high_rate: float
    threshold_single: float
    threshold_married: float


class DKAsk(_Strict):
    rate: float
    deposit_cap: float


class DKCorporate(_Strict):
    rate: float
    holding_admin_cost: float


class DKPersonalIncome(_Strict):
    am_rate: float
    bottom_rate: float
    personal_allowance: float
    middle_rate: float
    middle_threshold: float
    top_rate: float
    top_threshold: float
    toptop_rate: float
    toptop_threshold: float
    tax_ceiling: float
    default_municipal_rate: float


class DKCapitalIncome(_Strict):
    interest_deduction_low: float
    interest_deduction_high: float
    interest_deduction_threshold_single: float
    interest_deduction_threshold_married: float
    positive_rate: float


class DKParams(_Strict):
    country: str
    year: int
    currency: str
    share_income: DKShareIncome
    ask: DKAsk
    corporate: DKCorporate
    personal_income: DKPersonalIncome
    capital_income: DKCapitalIncome
    equity_dividend_yield: float
    typical_effective_rate: tuple[float, float]
    sources: dict[str, Source]

    @model_validator(mode="after")
    def _every_section_sourced(self):
        return _check_sources(self, {"share_income", "ask", "corporate", "personal_income", "capital_income"})


# ── Switzerland (Vaud) ───────────────────────────────────────────────────
class CHFederal(_Strict):
    single_knots: list[list[float]]
    married_knots: list[list[float]]
    top_rate: float
    child_tax_credit: float
    child_deduction: float
    married_deduction: float
    insurance_deduction_single: float
    insurance_deduction_married: float
    lump_sum_rate_fraction: float


class Municipality(_Strict):
    communal_coefficient: float
    property_tax_permille: float


class CHVaud(_Strict):
    income_knots: list[list[float]]
    income_top_rate: float
    wealth_knots: list[list[float]]
    wealth_top_rate: float
    wealth_exemption_single: float
    wealth_exemption_married: float
    cantonal_coefficient: float
    cantonal_income_reduction: float
    family_quotient_single: float
    family_quotient_married: float
    family_quotient_per_child: float
    health_insurance_deduction_single: float
    health_insurance_deduction_married: float
    health_insurance_deduction_child: float
    lump_sum_rate_fraction: float
    municipalities: dict[str, Municipality]


class CHProfessional(_Strict):
    rate: float
    min: float
    max: float


class CHSocial(_Strict):
    ahv_iv_eo_employee: float
    alv_employee: float
    alv_ceiling: float
    bvg_employee_default: float
    bvg_min_interest: float


class CHPillar3a(_Strict):
    cap_with_pillar2: float
    cap_without_pillar2: float


class CHWithholding(_Strict):
    rate: float


class CHParams(_Strict):
    country: str
    canton: str
    year: int
    currency: str
    federal: CHFederal
    vaud: CHVaud
    professional_expenses: CHProfessional
    social: CHSocial
    pillar3a: CHPillar3a
    withholding_tax: CHWithholding
    interest_deduction_cap_extra: float
    property_fiscal_value_ratio: float
    typical_effective_rate: tuple[float, float]
    sources: dict[str, Source]

    @model_validator(mode="after")
    def _every_section_sourced(self):
        return _check_sources(
            self, {"federal", "vaud", "social", "pillar3a", "withholding_tax", "property_fiscal_value_ratio"}
        )


def _check_sources(model, required: set[str]):
    missing = required - set(model.sources)
    if missing:
        raise ValueError(f"tax parameters without a source entry: {sorted(missing)}")
    return model


def _read(name: str) -> dict:
    path = CONFIG_DIR / name
    if not path.exists():
        raise FileNotFoundError(
            f"no tax config {path.name}; available: {sorted(p.name for p in CONFIG_DIR.glob('*.yaml'))}"
        )
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@lru_cache
def load_dk(year: int = 2026) -> DKParams:
    return DKParams(**_read(f"dk_{year}.yaml"))


@lru_cache
def load_ch(year: int = 2026, canton: str = "vd") -> CHParams:
    return CHParams(**_read(f"ch_{canton.lower()}_{year}.yaml"))
