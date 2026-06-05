"""
Base reranker interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any

from vectordb.base import SearchResult


class BaseReranker(ABC):
    """Abstract base class for rerankers."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.top_n = config.get("top_n", 5)
    
    @abstractmethod
    def rerank(
        self,
        query: str,
        results: List[SearchResult],
    ) -> List[SearchResult]:
        """Rerank search results."""
        pass
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return self.top_n > 0
