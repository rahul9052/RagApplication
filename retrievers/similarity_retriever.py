"""
Similarity-based retriever.
"""

from typing import List, Dict, Any, Optional

from retrievers.base import BaseRetriever
from vectordb.base import BaseVectorStore, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class SimilarityRetriever(BaseRetriever):
    """Retriever that uses similarity search."""
    
    def __init__(self, config: Dict[str, Any], vector_store: BaseVectorStore):
        super().__init__(config)
        self.vector_store = vector_store
    
    def retrieve(
        self,
        query_embedding: List[float],
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Retrieve documents using similarity search.
        
        Args:
            query_embedding: Query embedding vector
            filter_dict: Optional metadata filters
            
        Returns:
            List of search results
        """
        logger.info(f"Performing similarity search with top_k={self.top_k}")
        
        results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=self.top_k,
            filter_dict=filter_dict,
        )
        
        logger.info(f"Retrieved {len(results)} results")
        return results
