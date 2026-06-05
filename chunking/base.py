"""
Base chunker interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class Chunk:
    """Represents a text chunk with metadata."""
    
    def __init__(
        self,
        text: str,
        chunk_id: str,
        metadata: Dict[str, Any],
    ):
        self.text = text
        self.chunk_id = chunk_id
        self.metadata = metadata
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "text": self.text,
            "chunk_id": self.chunk_id,
            "metadata": self.metadata,
        }


class BaseChunker(ABC):
    """Abstract base class for chunkers."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.chunk_size = config.get("chunk_size", 1000)
        self.chunk_overlap = config.get("chunk_overlap", 200)
    
    @abstractmethod
    def chunk(self, text: str, document_id: str) -> List[Chunk]:
        """Chunk text into smaller pieces."""
        pass
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if self.chunk_size <= 0:
            return False
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_size:
            return False
        return True
