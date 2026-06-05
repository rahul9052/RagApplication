"""
Base embedding interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseEmbedding(ABC):
    """Abstract base class for embedding providers."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get("model", "BAAI/bge-large-en-v1.5")
        self.dimension = config.get("dimension", 1024)
    
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        pass
    
    @abstractmethod
    async def embed_async(self, text: str) -> List[float]:
        """Generate embedding asynchronously."""
        pass
    
    def get_dimension(self) -> int:
        """Get the embedding dimension."""
        return self.dimension
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return True
