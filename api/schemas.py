"""
Pydantic schemas for API request/response validation.
"""

from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field


class DocumentUploadRequest(BaseModel):
    """Request schema for document upload."""
    file_path: str = Field(..., description="Path to the document file")
    additional_metadata: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Additional metadata to attach to the document"
    )


class DocumentUploadResponse(BaseModel):
    """Response schema for document upload."""
    document_id: str
    chunk_count: int
    chunk_ids: List[str]
    metadata: Dict[str, Any]


class DocumentInfo(BaseModel):
    """Schema for document information."""
    document_id: str
    file_name: str
    chunk_count: int
    metadata: Dict[str, Any]


class DocumentListResponse(BaseModel):
    """Response schema for document list."""
    documents: List[DocumentInfo]
    total_count: int


class QueryRequest(BaseModel):
    """Request schema for query."""
    question: str = Field(..., description="User question")
    session_id: Optional[str] = Field(
        default=None,
        description="Session ID for conversation memory"
    )
    filter_dict: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Metadata filters for retrieval"
    )


class Source(BaseModel):
    """Schema for source citation."""
    document: str
    chunk_id: str
    score: float
    metadata: Dict[str, Any]


class QueryResponse(BaseModel):
    """Response schema for query."""
    answer: str
    sources: List[Source]
    context_used: int


class HealthResponse(BaseModel):
    """Response schema for health check."""
    status: str
    version: str
    components: Dict[str, str]


class ErrorResponse(BaseModel):
    """Response schema for errors."""
    error: str
    detail: Optional[str] = None
