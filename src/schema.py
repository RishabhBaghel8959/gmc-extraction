"""
QMS-mapped schema for GMC (Group Medical Cover) policy extraction.

Every "benefit-like" field uses the same BenefitField shape so downstream
QMS integration only has to understand one pattern, no matter which of the
~25 benefits it's reading. This uniformity is a deliberate design choice
(see README > Methodology) rather than an oversight.
"""

from __future__ import annotations
from enum import Enum
from typing import Optional, List
from pydantic import BaseModel, Field


class CoverageStatus(str, Enum):
    COVERED = "Covered"
    NOT_COVERED = "Not Covered"
    WAIVED_OFF = "Waived Off"
    APPLIED = "Applied"
    NOT_MENTIONED = "Not Mentioned"  # extractor could not find this in the document


class BenefitField(BaseModel):
    """Generic shape used for every coverage / limit / waiting-period field."""
    status: CoverageStatus = Field(
        description="Coverage/applicability status for this benefit."
    )
    value: Optional[str] = Field(
        default=None,
        description=(
            "The specific limit if applicable — e.g. '2% of SI per day', "
            "'Rs. 50,000', '30 days', '10%'. Keep the unit in the string "
            "(percentage, currency, days) exactly as it would be read by a human. "
            "Null if status makes a value inapplicable (e.g. Not Covered)."
        ),
    )
    notes: Optional[str] = Field(
        default=None,
        description="Any condition, exception, or nested clause worth preserving, in <=25 words.",
    )
    source_snippet: Optional[str] = Field(
        default=None,
        description="Short verbatim snippet (<=20 words) from the document this was extracted from, for auditability.",
    )


class InsurerInfo(BaseModel):
    insurer_name: Optional[str] = Field(default=None, description="Insurance company / underwriter name")
    tpa_name: Optional[str] = Field(default=None, description="Third Party Administrator name, if any")


class PreviousPolicyDetails(BaseModel):
    inception_date: Optional[str] = Field(default=None, description="Policy period start date, as written, e.g. '26-Apr-2024'")
    renewal_date: Optional[str] = Field(default=None, description="Policy period end date, as written")
    policy_tenure: Optional[str] = Field(default=None, description="Policy tenure, e.g. '12 months' or '365 days'")
    inception_premium: Optional[str] = Field(default=None, description="Total premium amount for the period, with currency")


class PolicyStructure(BaseModel):
    family_structure: List[str] = Field(
        default_factory=list,
        description="Which relations are covered, subset of: Employee, Spouse, Children, Parents, Parents-in-law",
    )
    sum_insured_tiers: List[str] = Field(
        default_factory=list,
        description="Each distinct Sum Insured tier offered, as written (e.g. '5,00,000')",
    )


class Demographics(BaseModel):
    employees: Optional[int] = None
    spouses: Optional[int] = None
    children: Optional[int] = None
    parents_or_parents_in_law: Optional[int] = None
    total_lives_covered: Optional[int] = None


class RoomRentHospitalization(BaseModel):
    room_rent: BenefitField
    icu_charges: BenefitField
    pre_hospitalization: BenefitField
    post_hospitalization: BenefitField


class Maternity(BaseModel):
    nine_month_waiting_period: BenefitField
    baby_day_one_cover: BenefitField
    vaccination_coverage: BenefitField
    normal_delivery_metro: BenefitField
    normal_delivery_non_metro: BenefitField
    c_section_metro: BenefitField
    c_section_non_metro: BenefitField


class WaitingPeriods(BaseModel):
    initial_30_day: BenefitField
    first_second_year: BenefitField
    pre_existing_disease: BenefitField


class OtherBenefits(BaseModel):
    day_care_expenses: BenefitField
    opd_benefit: BenefitField
    teleconsultation: BenefitField
    pharmacy_discount: BenefitField
    domiciliary_hospitalization: BenefitField
    annual_health_checkup: BenefitField
    modern_treatment: BenefitField
    bariatric_treatment: BenefitField
    psychiatric_treatment: BenefitField
    ayush_treatment: BenefitField
    lgbtq_coverage: BenefitField
    live_in_partner_coverage: BenefitField
    organ_donor_expenses: BenefitField


class InfertilityAmbulance(BaseModel):
    infertility_treatment: BenefitField
    surrogacy: BenefitField
    ambulance_charges: BenefitField
    air_ambulance_charges: BenefitField


class BufferWaiver(BaseModel):
    corporate_buffer_limit: BenefitField
    disease_wise_capping: BenefitField


class ExtractionMetadata(BaseModel):
    source_file: str
    extraction_method: str = Field(description="'llm' or 'rule_based_fallback'")
    model: Optional[str] = None
    warnings: List[str] = Field(default_factory=list)


class GMCPolicyExtraction(BaseModel):
    insurer: InsurerInfo
    previous_policy: PreviousPolicyDetails
    policy_structure: PolicyStructure
    demographics: Demographics
    room_rent_hospitalization: RoomRentHospitalization
    maternity: Maternity
    waiting_periods: WaitingPeriods
    other_benefits: OtherBenefits
    infertility_ambulance: InfertilityAmbulance
    buffer_waiver: BufferWaiver
    metadata: ExtractionMetadata


def _default_field() -> dict:
    return {"status": CoverageStatus.NOT_MENTIONED.value, "value": None, "notes": None, "source_snippet": None}


def build_skeleton_extraction(source_file: str, extraction_method: str) -> dict:
    """A schema-valid, all-'Not Mentioned' skeleton.

    Used (a) as the base the LLM's real answer is merged onto, and
    (b) as the full fallback when no LLM is available / it fails, so
    the pipeline never emits a malformed or partial JSON document.
    """
    return {
        "insurer": {"insurer_name": None, "tpa_name": None},
        "previous_policy": {
            "inception_date": None, "renewal_date": None,
            "policy_tenure": None, "inception_premium": None,
        },
        "policy_structure": {"family_structure": [], "sum_insured_tiers": []},
        "demographics": {
            "employees": None, "spouses": None, "children": None,
            "parents_or_parents_in_law": None, "total_lives_covered": None,
        },
        "room_rent_hospitalization": {
            k: _default_field() for k in
            ["room_rent", "icu_charges", "pre_hospitalization", "post_hospitalization"]
        },
        "maternity": {
            k: _default_field() for k in [
                "nine_month_waiting_period", "baby_day_one_cover", "vaccination_coverage",
                "normal_delivery_metro", "normal_delivery_non_metro",
                "c_section_metro", "c_section_non_metro",
            ]
        },
        "waiting_periods": {
            k: _default_field() for k in
            ["initial_30_day", "first_second_year", "pre_existing_disease"]
        },
        "other_benefits": {
            k: _default_field() for k in [
                "day_care_expenses", "opd_benefit", "teleconsultation", "pharmacy_discount",
                "domiciliary_hospitalization", "annual_health_checkup", "modern_treatment",
                "bariatric_treatment", "psychiatric_treatment", "ayush_treatment",
                "lgbtq_coverage", "live_in_partner_coverage", "organ_donor_expenses",
            ]
        },
        "infertility_ambulance": {
            k: _default_field() for k in
            ["infertility_treatment", "surrogacy", "ambulance_charges", "air_ambulance_charges"]
        },
        "buffer_waiver": {
            k: _default_field() for k in ["corporate_buffer_limit", "disease_wise_capping"]
        },
        "metadata": {
            "source_file": source_file, "extraction_method": extraction_method,
            "model": None, "warnings": [],
        },
    }


def gmc_tool_schema() -> dict:
    """Return the LLM JSON schema used to guide structured extraction.

    We strip 'metadata' from the model schema — that block is filled in by
    the pipeline (source file, method, warnings), not by the LLM.
    """
    full = GMCPolicyExtraction.model_json_schema()
    full["properties"].pop("metadata", None)
    if "required" in full:
        full["required"] = [f for f in full["required"] if f != "metadata"]
    return full
