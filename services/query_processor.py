"""
Query processing layer for cleaning, normalizing, and rewriting queries.
"""

import re
from typing import List, Dict, Any, Optional

from utils.logger import get_logger
from utils.helpers import clean_text

logger = get_logger(__name__)


class QueryProcessor:
    """Process and transform user queries."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.enable_multi_query = self.config.get("enable_multi_query", False)
        self.enable_query_rewriting = self.config.get("enable_query_rewriting", True)
    
    def process(self, query: str) -> str:
        """
        Process a query by cleaning and normalizing it.
        
        Args:
            query: Raw user query
            
        Returns:
            Processed query
        """
        # Clean the query
        processed = clean_text(query)
        
        # Normalize
        processed = self._normalize(processed)
        
        logger.debug(f"Processed query: '{query}' -> '{processed}'")
        return processed
    
    def _normalize(self, text: str) -> str:
        """Normalize text."""
        # Convert to lowercase for consistency
        text = text.lower()
        
        # Remove extra spaces
        text = re.sub(r'\s+', ' ', text)
        
        return text.strip()
    
    def rewrite_query(self, query: str, context: Optional[str] = None) -> str:
        """
        Rewrite a query for better retrieval.
        
        Args:
            query: Original query
            context: Optional context from conversation history
            
        Returns:
            Rewritten query
        """
        if not self.enable_query_rewriting:
            return query
        
        # Simple query expansion
        # In production, this could use an LLM to rewrite queries
        rewritten = query
        
        # Add context if available
        if context:
            rewritten = f"{context} {query}"
        
        return rewritten
    
    def generate_multi_queries(self, query: str) -> List[str]:
        """
        Generate multiple queries for better retrieval.
        
        Args:
            query: Original query
            
        Returns:
            List of query variations
        """
        if not self.enable_multi_query:
            return [query]
        
        queries = [query]
        
        # Simple query variations
        # In production, this could use an LLM to generate variations
        
        # Add question form
        if not query.endswith('?'):
            queries.append(f"What is {query}?")
            queries.append(f"How does {query} work?")
        
        # Remove stop words for keyword search
        keywords = self._extract_keywords(query)
        if keywords:
            queries.append(" ".join(keywords))
        
        return list(set(queries))  # Remove duplicates
    
    def _extract_keywords(self, query: str) -> List[str]:
        """Extract keywords from query."""
        # Simple keyword extraction
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
                     'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'should',
                     'could', 'may', 'might', 'must', 'shall', 'can', 'to', 'of', 'in',
                     'for', 'on', 'with', 'at', 'by', 'from', 'as', 'into', 'through',
                     'during', 'before', 'after', 'above', 'below', 'between', 'under',
                     'again', 'further', 'then', 'once', 'here', 'there', 'when', 'where',
                     'why', 'how', 'all', 'each', 'few', 'more', 'most', 'other', 'some',
                     'such', 'no', 'nor', 'not', 'only', 'own', 'same', 'so', 'than',
                     'too', 'very', 'just', 'and', 'but', 'if', 'or', 'because', 'until',
                     'while', 'about', 'against', 'between', 'into', 'through', 'during'}
        
        words = query.lower().split()
        keywords = [w for w in words if w not in stop_words and len(w) > 2]
        
        return keywords
