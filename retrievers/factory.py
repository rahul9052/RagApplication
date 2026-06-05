"""
Retriever Factory for creating retriever instances based on configuration.
"""

from typing import Dict, Any, Optional
from retrievers.base import BaseRetriever
from retrievers.similarity_retriever import SimilarityRetriever
from retrievers.mmr_retriever import MMRRetriever
from retrievers.hybrid_retriever import HybridRetriever
from vectordb.base import BaseVectorStore
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class RetrieverFactory:
    """Factory class for creating retriever instances."""
    
    _retriever_classes = {
        "similarity": SimilarityRetriever,
        "mmr": MMRRetriever,
        "hybrid": HybridRetriever,
    }
    
    @classmethod
    def create(
        cls,
        strategy: str = None,
        config: Dict[str, Any] = None,
        vector_store: BaseVectorStore = None,
    ) -> BaseRetriever:
        """
        Create a retriever instance based on the strategy.
        
        Args:
            strategy: The retrieval strategy (e.g., 'similarity', 'mmr', 'hybrid')
            config: Optional configuration dictionary
            vector_store: The vector store instance to use
            
        Returns:
            An instance of the specified retriever
        """
        settings = get_settings()
        
        if strategy is None:
            strategy = settings.RETRIEVAL_STRATEGY.lower()
        
        if config is None:
            config = cls._get_config_for_strategy(strategy, settings)
        
        strategy = strategy.lower()
        
        if strategy not in cls._retriever_classes:
            raise ValueError(
                f"Unsupported retrieval strategy: {strategy}. "
                f"Supported strategies: {list(cls._retriever_classes.keys())}"
            )
        
        logger.info(f"Creating retriever instance for strategy: {strategy}")
        
        retriever_class = cls._retriever_classes[strategy]
        retriever_instance = retriever_class(config, vector_store)
        
        if not retriever_instance.validate_config():
            logger.warning(f"Configuration validation failed for strategy: {strategy}")
        
        return retriever_instance
    
    @classmethod
    def _get_config_for_strategy(cls, strategy: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific strategy from settings."""
        config = {
            "top_k": settings.TOP_K,
        }
        
        if strategy == "mmr":
            config.update({
                "lambda_mult": 0.5,
                "fetch_k": 20,
            })
        elif strategy == "hybrid":
            config.update({
                "alpha": 0.7,
            })
        
        return config
    
    @classmethod
    def register_strategy(cls, name: str, retriever_class: type) -> None:
        """
        Register a custom retrieval strategy.
        
        Args:
            name: The strategy name
            retriever_class: The retriever class (must inherit from BaseRetriever)
        """
        if not issubclass(retriever_class, BaseRetriever):
            raise ValueError("Retriever class must inherit from BaseRetriever")
        
        cls._retriever_classes[name.lower()] = retriever_class
        logger.info(f"Registered custom retrieval strategy: {name}")
    
    @classmethod
    def get_supported_strategies(cls) -> list:
        """Get list of supported retrieval strategies."""
        return list(cls._retriever_classes.keys())
