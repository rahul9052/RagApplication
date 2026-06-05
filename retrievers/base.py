"""
Base retriever interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

from vectordb.base import SearchResult


class BaseRetriever(ABC):
    """Abstract base class for retrievers."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.top_k = config.get("top_k", 5)
    
    @abstractmethod
    def retrieve(
        self,
        query_embedding: List[float],
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Retrieve relevant documents."""
        pass
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return self.top_k > 0
