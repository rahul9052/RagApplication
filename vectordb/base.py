"""
Base vector store interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Tuple


class DocumentChunk:
    """Represents a document chunk with metadata."""
    
    def __init__(
        self,
        chunk_id: str,
        text: str,
        embedding: List[float],
        metadata: Dict[str, Any],
    ):
        self.chunk_id = chunk_id
        self.text = text
        self.embedding = embedding
        self.metadata = metadata
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk_id,
            "text": self.text,
            "embedding": self.embedding,
            "metadata": self.metadata,
        }


class SearchResult:
    """Represents a search result with score."""
    
    def __init__(
        self,
        chunk: DocumentChunk,
        score: float,
    ):
        self.chunk = chunk
        self.score = score
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "chunk_id": self.chunk.chunk_id,
            "text": self.chunk.text,
            "score": self.score,
            "metadata": self.chunk.metadata,
        }


class BaseVectorStore(ABC):
    """Abstract base class for vector stores."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.collection_name = config.get("collection_name", "rag_documents")
    
    @abstractmethod
    def add_documents(
        self,
        chunks: List[DocumentChunk],
        batch_size: int = 100,
    ) -> List[str]:
        """Add document chunks to the vector store."""
        pass
    
    @abstractmethod
    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for similar documents."""
        pass
    
    @abstractmethod
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document."""
        pass
    
    @abstractmethod
    def delete_collection(self) -> bool:
        """Delete the entire collection."""
        pass
    
    @abstractmethod
    def get_document_count(self) -> int:
        """Get the total number of documents in the store."""
        pass
    
    @abstractmethod
    def get_chunk_count(self) -> int:
        """Get the total number of chunks in the store."""
        pass
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return True
