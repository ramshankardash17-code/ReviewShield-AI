"""Pydantic v2 request and response schemas for ReviewShield AI API v1."""

from typing import List, Optional

from pydantic import BaseModel, Field


class AnalyzeReviewRequest(BaseModel):
    review_text: str = Field(..., min_length=3, max_length=10000)
    rating: float = Field(..., ge=1.0, le=5.0)
    product_category: str = Field(default="General", min_length=1, max_length=120)
    product_id: Optional[str] = Field(default=None, max_length=120)
    product_name: Optional[str] = Field(default=None, max_length=255)
    reviewer_id: Optional[str] = Field(default=None, max_length=120)
    verified_purchase: Optional[bool] = None
    save_to_db: bool = True


class InvestigationCreateRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=255)
    description: Optional[str] = Field(default=None, max_length=3000)
    priority: str = Field(default="Medium", pattern="^(Low|Medium|High|Critical)$")
    review_ids: List[int] = Field(default_factory=list)
    initial_note: Optional[str] = Field(default=None, max_length=2000)


class InvestigationUpdateRequest(BaseModel):
    status: Optional[str] = Field(default=None, pattern="^(New|Under Review|Escalated|Reviewed|Closed)$")
    priority: Optional[str] = Field(default=None, pattern="^(Low|Medium|High|Critical)$")
    human_decision: Optional[str] = Field(default=None, max_length=80)


class InvestigationNoteRequest(BaseModel):
    note: str = Field(..., min_length=2, max_length=2000)


class AssistantChatRequest(BaseModel):
    question: str = Field(..., min_length=2, max_length=2000)
    review_id: Optional[int] = None
    dataset_id: Optional[int] = None


class ReportGenerateRequest(BaseModel):
    title: str = Field(default="ReviewShield AI Investigation Report", min_length=3, max_length=200)
    format: str = Field(default="pdf", pattern="^(pdf|csv)$")
    investigation_id: Optional[int] = None
    review_id: Optional[int] = None
    dataset_id: Optional[int] = None
