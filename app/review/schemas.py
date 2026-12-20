from typing import List, Literal, Optional
from pydantic import BaseModel, Field

RiskLevel = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]


class SourceCitation(BaseModel):
    document_id: str
    page: int | str
    chunk_id: str


class Finding(BaseModel):
    category: str = Field(..., description="The policy category, e.g., termination, liability")
    severity: RiskLevel = Field(..., description="LOW, MEDIUM, HIGH, or CRITICAL")
    issue: str = Field(..., description="Description of the issue or violation")
    contract_value: Optional[str] = Field("N/A", description="The value found in the contract")
    contract_excerpt: Optional[str] = Field("", description="Verbatim quotation or sentence from the contract text")
    policy_requirement: Optional[str] = Field("N/A", description="The requirement from the policy")
    explanation: Optional[str] = Field("", description="Explanation of why this is an issue")
    source: Optional[SourceCitation] = Field(
        default_factory=lambda: SourceCitation(document_id="Unknown", page="Unknown", chunk_id="Unknown")
    )
    requires_review: bool = Field(True, description="Whether this requires human review")


class ReviewResult(BaseModel):
    contract_id: str
    overall_risk: RiskLevel = Field(..., description="LOW, MEDIUM, HIGH, or CRITICAL")
    findings: List[Finding]
