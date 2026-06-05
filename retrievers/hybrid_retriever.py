"""
Hybrid retriever combining vector and keyword search.
"""

from typing import List, Dict, Any, Optional
import re

from retrievers.base import BaseRetriever
from vectordb.base import BaseVectorStore, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class HybridRetriever(BaseRetriever):
    """Retriever that combines vector similarity with keyword matching."""
    
    def __init__(self, config: Dict[str, Any], vector_store: BaseVectorStore):
        super().__init__(config)
        self.vector_store = vector_store
        self.alpha = config.get("alpha", 0.7)  # Weight for vector search (0-1)
        self.keyword_weight = 1 - self.alpha
    
    def retrieve(
        self,
        query_embedding: List[float],
        filter_dict: Optional[Dict[str, Any]] = None,
        query_text: Optional[str] = None,
    ) -> List[SearchResult]:
        """
        Retrieve documents using hybrid search.
        
        Args:
            query_embedding: Query embedding vector
            filter_dict: Optional metadata filters
            query_text: Original query text for keyword matching
            
        Returns:
            List of search results with combined scores
        """
        logger.info(f"Performing hybrid search with alpha={self.alpha}")
        
        # Get vector search results
        vector_results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=self.top_k * 2,  # Fetch more for re-ranking
            filter_dict=filter_dict,
        )
        
        if not query_text:
            # No query text, return vector results
            return vector_results[:self.top_k]
        
        # Apply keyword matching
        results = self._combine_scores(vector_results, query_text)
        
        # Sort by combined score and return top_k
        results.sort(key=lambda x: x.score, reverse=True)
        
        logger.info(f"Retrieved {len(results[:self.top_k])} hybrid results")
        return results[:self.top_k]
    
    def _combine_scores(
        self,
        results: List[SearchResult],
        query_text: str,
    ) -> List[SearchResult]:
        """Combine vector similarity scores with keyword matching scores."""
        query_terms = self._extract_terms(query_text)
        
        for result in results:
            # Normalize vector score to 0-1
            vector_score = max(0, min(1, result.score))
            
            # Calculate keyword score
            keyword_score = self._calculate_keyword_score(result.chunk.text, query_terms)
            
            # Combine scores
            combined_score = (
                self.alpha * vector_score +
                self.keyword_weight * keyword_score
            )
            
            # Update score (create new SearchResult with combined score)
            result.score = combined_score
        
        return results
    
    def _extract_terms(self, query: str) -> List[str]:
        """Extract search terms from query."""
        # Simple term extraction
        terms = re.findall(r'\w+', query.lower())
        return [t for t in terms if len(t) > 2]  # Filter short terms
    
    def _calculate_keyword_score(self, text: str, query_terms: List[str]) -> float:
        """Calculate keyword matching score."""
        text_lower = text.lower()
        
        if not query_terms:
            return 0.0
        
        matches = 0
        for term in query_terms:
            if term in text_lower:
                matches += 1
        
        # Score based on term coverage
        return matches / len(query_terms)
