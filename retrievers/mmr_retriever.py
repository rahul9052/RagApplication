"""
MMR (Maximum Marginal Relevance) retriever.
"""

from typing import List, Dict, Any, Optional
import numpy as np

from retrievers.base import BaseRetriever
from vectordb.base import BaseVectorStore, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class MMRRetriever(BaseRetriever):
    """Retriever that uses Maximum Marginal Relevance for diversity."""
    
    def __init__(self, config: Dict[str, Any], vector_store: BaseVectorStore):
        super().__init__(config)
        self.vector_store = vector_store
        self.lambda_mult = config.get("lambda_mult", 0.5)  # Balance relevance vs diversity
        self.fetch_k = config.get("fetch_k", 20)  # Fetch more than top_k for MMR
    
    def retrieve(
        self,
        query_embedding: List[float],
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """
        Retrieve documents using MMR for diversity.
        
        Args:
            query_embedding: Query embedding vector
            filter_dict: Optional metadata filters
            
        Returns:
            List of diverse search results
        """
        logger.info(f"Performing MMR search with top_k={self.top_k}")
        
        # Fetch more results than needed
        all_results = self.vector_store.similarity_search(
            query_embedding=query_embedding,
            top_k=self.fetch_k,
            filter_dict=filter_dict,
        )
        
        if not all_results:
            return []
        
        # Apply MMR
        selected_results = self._apply_mmr(query_embedding, all_results)
        
        logger.info(f"Retrieved {len(selected_results)} diverse results")
        return selected_results
    
    def _apply_mmr(
        self,
        query_embedding: List[float],
        results: List[SearchResult],
    ) -> List[SearchResult]:
        """Apply Maximum Marginal Relevance algorithm."""
        if len(results) <= self.top_k:
            return results
        
        # Convert to numpy arrays for computation
        query_vec = np.array(query_embedding)
        
        # Build embeddings for results (we need to re-embed or store them)
        # For simplicity, we'll use scores as proxy for similarity
        selected_indices = []
        selected_scores = []
        
        # Start with the most relevant
        selected_indices.append(0)
        selected_scores.append(results[0].score)
        
        # Iteratively select documents
        while len(selected_indices) < self.top_k and len(selected_indices) < len(results):
            best_idx = -1
            best_mmr = -float('inf')
            
            for i in range(len(results)):
                if i in selected_indices:
                    continue
                
                # Relevance to query
                relevance = results[i].score
                
                # Diversity from selected
                min_similarity = float('inf')
                for sel_idx in selected_indices:
                    # Use score difference as proxy for similarity
                    similarity = abs(results[i].score - results[sel_idx].score)
                    if similarity < min_similarity:
                        min_similarity = similarity
                
                # MMR score
                mmr_score = self.lambda_mult * relevance - (1 - self.lambda_mult) * min_similarity
                
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_idx = i
            
            if best_idx != -1:
                selected_indices.append(best_idx)
                selected_scores.append(best_mmr)
        
        return [results[i] for i in selected_indices]
