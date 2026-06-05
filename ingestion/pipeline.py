"""
Document ingestion pipeline.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
from datetime import datetime

from ingestion.document_loader import DocumentLoader
from ingestion.text_cleaner import TextCleaner
from utils.logger import get_logger
from utils.helpers import generate_document_id, format_metadata

logger = get_logger(__name__)


class DocumentIngestionPipeline:
    """Pipeline for ingesting documents into the RAG system."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.loader = DocumentLoader()
        self.cleaner = TextCleaner(self.config.get("cleaning", {}))
    
    def ingest(
        self,
        file_path: str,
        additional_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a single document.
        
        Args:
            file_path: Path to the document file
            additional_metadata: Additional metadata to attach
            
        Returns:
            Dictionary containing document data and metadata
        """
        logger.info(f"Starting ingestion for: {file_path}")
        
        # Load document
        doc_data = self.loader.load(file_path)
        raw_text = doc_data["text"]
        file_metadata = doc_data.get("metadata", {})
        
        # Clean text
        cleaned_text = self.cleaner.clean(raw_text)
        
        # Generate document ID
        document_id = generate_document_id(file_path)
        
        # Build metadata
        metadata = {
            "document_id": document_id,
            "file_name": doc_data["file_name"],
            "file_type": doc_data["file_type"],
            "file_path": file_path,
            "created_date": datetime.utcnow().isoformat(),
            "character_count": len(cleaned_text),
            "word_count": len(cleaned_text.split()),
            **file_metadata,
        }
        
        # Add additional metadata
        if additional_metadata:
            metadata.update(additional_metadata)
        
        # Format metadata for storage
        metadata = format_metadata(metadata)
        
        result = {
            "document_id": document_id,
            "text": cleaned_text,
            "metadata": metadata,
            "raw_text": raw_text,
        }
        
        logger.info(f"Successfully ingested document: {document_id}")
        return result
    
    def ingest_directory(
        self,
        directory_path: str,
        recursive: bool = True,
        additional_metadata: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Ingest all documents from a directory.
        
        Args:
            directory_path: Path to the directory
            recursive: Whether to search recursively
            additional_metadata: Additional metadata to attach to all documents
            
        Returns:
            List of document data dictionaries
        """
        logger.info(f"Starting directory ingestion for: {directory_path}")
        
        directory = Path(directory_path)
        if not directory.exists():
            raise ValueError(f"Directory does not exist: {directory_path}")
        
        # Find all supported files
        if recursive:
            files = list(directory.rglob("*"))
        else:
            files = list(directory.glob("*"))
        
        # Filter for files only
        files = [f for f in files if f.is_file()]
        
        results = []
        for file_path in files:
            try:
                result = self.ingest(str(file_path), additional_metadata)
                results.append(result)
            except Exception as e:
                logger.error(f"Failed to ingest {file_path}: {e}")
                continue
        
        logger.info(f"Successfully ingested {len(results)} documents from directory")
        return results
    
    def validate_document(self, text: str) -> bool:
        """
        Validate that a document has sufficient content.
        
        Args:
            text: The document text
            
        Returns:
            True if valid, False otherwise
        """
        if not text or len(text.strip()) < 10:
            logger.warning("Document text is too short or empty")
            return False
        
        return True
