"""
Chunker Factory for creating chunker instances based on configuration.
"""

from typing import Dict, Any
from chunking.base import BaseChunker
from chunking.recursive_chunker import RecursiveChunker
from chunking.token_chunker import TokenChunker
from chunking.semantic_chunker import SemanticChunker
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class ChunkerFactory:
    """Factory class for creating chunker instances."""
    
    _chunker_classes = {
        "recursive": RecursiveChunker,
        "token": TokenChunker,
        "semantic": SemanticChunker,
    }
    
    @classmethod
    def create(cls, strategy: str = None, config: Dict[str, Any] = None) -> BaseChunker:
        """
        Create a chunker instance based on the strategy.
        
        Args:
            strategy: The chunking strategy (e.g., 'recursive', 'token', 'semantic')
            config: Optional configuration dictionary
            
        Returns:
            An instance of the specified chunker
        """
        settings = get_settings()
        
        if strategy is None:
            strategy = settings.CHUNKING_STRATEGY.lower()
        
        if config is None:
            config = cls._get_config_for_strategy(strategy, settings)
        
        strategy = strategy.lower()
        
        if strategy not in cls._chunker_classes:
            raise ValueError(
                f"Unsupported chunking strategy: {strategy}. "
                f"Supported strategies: {list(cls._chunker_classes.keys())}"
            )
        
        logger.info(f"Creating chunker instance for strategy: {strategy}")
        
        chunker_class = cls._chunker_classes[strategy]
        chunker_instance = chunker_class(config)
        
        if not chunker_instance.validate_config():
            logger.warning(f"Configuration validation failed for strategy: {strategy}")
        
        return chunker_instance
    
    @classmethod
    def _get_config_for_strategy(cls, strategy: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific strategy from settings."""
        config = {
            "chunk_size": settings.CHUNK_SIZE,
            "chunk_overlap": settings.CHUNK_OVERLAP,
        }
        
        if strategy == "token":
            config.update({
                "encoding": "cl100k_base",
            })
        elif strategy == "semantic":
            config.update({
                "embedding_model": "all-MiniLM-L6-v2",
                "similarity_threshold": 0.7,
            })
        elif strategy == "recursive":
            config.update({
                "separators": ["\n\n", "\n", ". ", " ", ""],
            })
        
        return config
    
    @classmethod
    def register_strategy(cls, name: str, chunker_class: type) -> None:
        """
        Register a custom chunking strategy.
        
        Args:
            name: The strategy name
            chunker_class: The chunker class (must inherit from BaseChunker)
        """
        if not issubclass(chunker_class, BaseChunker):
            raise ValueError("Chunker class must inherit from BaseChunker")
        
        cls._chunker_classes[name.lower()] = chunker_class
        logger.info(f"Registered custom chunking strategy: {name}")
    
    @classmethod
    def get_supported_strategies(cls) -> list:
        """Get list of supported chunking strategies."""
        return list(cls._chunker_classes.keys())
