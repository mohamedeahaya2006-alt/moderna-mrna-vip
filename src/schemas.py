"""Validated structured output schema for educational safety reports."""

from pydantic import BaseModel, ConfigDict, Field, field_validator

REQUIRED_DISCLAIMER = (
    "Student engineering project output — not real clinical guidance, "
    "eligibility determination, or dose recommendation."
)


class ClinicalSafetyReport(BaseModel):
    """Five-field structured output; it is not a clinical recommendation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    Eligible_For_Vaccine: bool = Field(
        description="Educational boolean field; not a real eligibility decision."
    )
    Recommended_Dose_mg: float = Field(
        description="Educational dose field in milligrams; 1000 mcg equals 1 mg."
    )
    Reasoning_Steps: list[str] = Field(
        description="Evidence-grounded explanation steps using supplied inputs only."
    )
    FDA_Safety_Warnings_Cited: list[str] = Field(
        description=(
            "Quoted supplied educational-reference excerpts; the source is not an "
            "official FDA publication."
        )
    )
    Disclaimer: str = Field(
        description="Required non-empty educational disclaimer."
    )

    @field_validator("Reasoning_Steps")
    @classmethod
    def require_meaningful_reasoning(cls, value: list[str]) -> list[str]:
        if not value:
            raise ValueError("Reasoning_Steps must contain at least one step.")
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("Reasoning_Steps entries must be non-empty strings.")
        return value

    @field_validator("FDA_Safety_Warnings_Cited")
    @classmethod
    def require_meaningful_citations(cls, value: list[str]) -> list[str]:
        if any(not isinstance(item, str) or not item.strip() for item in value):
            raise ValueError("FDA_Safety_Warnings_Cited entries must be non-empty strings.")
        return value

    @field_validator("Disclaimer")
    @classmethod
    def require_disclaimer(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Disclaimer must be present and non-empty.")
        if value != REQUIRED_DISCLAIMER:
            raise ValueError(f"Disclaimer must exactly equal: {REQUIRED_DISCLAIMER}")
        return value
