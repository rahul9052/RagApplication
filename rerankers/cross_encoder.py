"""
Cross-encoder reranker.
"""

from typing import List, Dict, Any

from rerankers.base import BaseReranker
from vectordb.base import SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class CrossEncoderReranker(BaseReranker):
    """Reranker using cross-encoder models."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_name = config.get("model", "cross-encoder/ms-marco-MiniLM-L-6-v2")
        
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise
    
    def rerank(
        self,
        query: str,
        results: List[SearchResult],
    ) -> List[SearchResult]:
        """
        Rerank results using cross-encoder.
        
        Args:
            query: The original query
            results: Initial search results
            
        Returns:
            Reranked search results
        """
        if not results:
            return []
        
        logger.info(f"Reranking {len(results)} results with cross-encoder")
        
        # Prepare query-document pairs
        pairs = [[query, result.chunk.text] for result in results]
        
        # Compute scores
        scores = self.model.predict(pairs)
        
        # Update scores and sort
        for result, score in zip(results, scores):
            result.score = float(score)
        
        # Sort by new scores
        results.sort(key=lambda x: x.score, reverse=True)
        
        # Return top_n
        reranked = results[:self.top_n]
        logger.info(f"Reranked to {len(reranked)} results")
        
        return reranked
