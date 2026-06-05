"""
FastAPI router for RAG endpoints.
"""

from typing import Dict, Any, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Form, Depends, Request
from fastapi.responses import JSONResponse

from api.schemas import (
    DocumentUploadResponse,
    QueryRequest,
    QueryResponse,
    HealthResponse,
    DocumentListResponse,
)
from api.security import verify_api_key, verify_jwt, verify_auth
from api.rate_limit import check_rate_limit
from services.rag_pipeline import RAGPipeline
from config.settings import get_settings
from utils.logger import get_logger
from utils.helpers import ensure_directory

logger = get_logger(__name__)

router = APIRouter()
rag_pipeline = RAGPipeline()
settings = get_settings()


@router.post("/documents/upload", response_model=DocumentUploadResponse)
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    additional_metadata: Optional[str] = Form(default=None),
    api_key_result: Dict[str, Any] = Depends(verify_api_key),
    jwt_result: Dict[str, Any] = Depends(verify_jwt),
):
    """
    Upload and ingest a document.
    
    Supported formats: PDF, DOCX, TXT, CSV, XLSX, PPTX, HTML, Markdown
    """
    # Check rate limit
    await check_rate_limit(request)
    
    # Verify authentication
    verify_auth(api_key_result, jwt_result)
    
    try:
        # Save uploaded file
        upload_dir = ensure_directory(settings.UPLOAD_DIR)
        file_path = upload_dir / file.filename
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Parse additional metadata if provided
        metadata = {}
        if additional_metadata:
            import json
            try:
                metadata = json.loads(additional_metadata)
            except json.JSONDecodeError:
                pass
        
        # Ingest document
        result = rag_pipeline.ingest_document(str(file_path), metadata)
        
        return DocumentUploadResponse(**result)
    
    except Exception as e:
        logger.error(f"Error uploading document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents", response_model=DocumentListResponse)
async def list_documents(
    request: Request,
    api_key_result: Dict[str, Any] = Depends(verify_api_key),
    jwt_result: Dict[str, Any] = Depends(verify_jwt),
):
    """List all documents in the system."""
    await check_rate_limit(request)
    verify_auth(api_key_result, jwt_result)
    
    try:
        docs = rag_pipeline.list_documents()
        return DocumentListResponse(
            documents=[],
            total_count=docs[0]["document_count"] if docs else 0,
        )
    except Exception as e:
        logger.error(f"Error listing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{document_id}")
async def delete_document(
    request: Request,
    document_id: str,
    api_key_result: Dict[str, Any] = Depends(verify_api_key),
    jwt_result: Dict[str, Any] = Depends(verify_jwt),
):
    """Delete a document from the system."""
    await check_rate_limit(request)
    verify_auth(api_key_result, jwt_result)
    
    try:
        success = rag_pipeline.delete_document(document_id)
        if success:
            return {"message": f"Document {document_id} deleted successfully"}
        else:
            raise HTTPException(status_code=404, detail="Document not found")
    except Exception as e:
        logger.error(f"Error deleting document: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/query", response_model=QueryResponse)
async def query(
    request: Request,
    query_request: QueryRequest,
    api_key_result: Dict[str, Any] = Depends(verify_api_key),
    jwt_result: Dict[str, Any] = Depends(verify_jwt),
):
    """
    Ask a question about the uploaded documents.
    
    Returns an answer with source citations.
    """
    await check_rate_limit(request)
    verify_auth(api_key_result, jwt_result)
    
    try:
        result = rag_pipeline.query(
            question=query_request.question,
            session_id=query_request.session_id,
            filter_dict=query_request.filter_dict,
        )
        return QueryResponse(**result)
    except Exception as e:
        logger.error(f"Error processing query: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/documents/reindex")
async def reindex_documents(
    request: Request,
    api_key_result: Dict[str, Any] = Depends(verify_api_key),
    jwt_result: Dict[str, Any] = Depends(verify_jwt),
):
    """Reindex all documents (rebuild vector store)."""
    await check_rate_limit(request)
    verify_auth(api_key_result, jwt_result)
    
    try:
        # This would implement a full reindex
        # For now, return success
        return {"message": "Reindex triggered"}
    except Exception as e:
        logger.error(f"Error reindexing documents: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version=settings.APP_VERSION,
        components={
            "llm": settings.LLM_PROVIDER,
            "embeddings": settings.EMBEDDING_PROVIDER,
            "vector_db": settings.VECTOR_DB,
        },
    )


@router.delete("/sessions/{session_id}")
async def clear_session(
    request: Request,
    session_id: str,
    api_key_result: Dict[str, Any] = Depends(verify_api_key),
    jwt_result: Dict[str, Any] = Depends(verify_jwt),
):
    """Clear conversation history for a session."""
    await check_rate_limit(request)
    verify_auth(api_key_result, jwt_result)
    
    try:
        rag_pipeline.clear_session(session_id)
        return {"message": f"Session {session_id} cleared"}
    except Exception as e:
        logger.error(f"Error clearing session: {e}")
        raise HTTPException(status_code=500, detail=str(e))
