from typing import List, Optional
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    conversation_id: Optional[str] = "default_session"
    category_filter: Optional[str] = None


class SourceCitation(BaseModel):
    document: str
    category: str
    section: str
    page: int
    effective_date: str
    confidence: float
    snippet: str


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceCitation]
    grounded: bool
    confidence_level: str  # "High", "Medium", "Low", or "None"
    standalone_query: str
    conversation_id: str
