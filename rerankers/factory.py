"""
Reranker Factory for creating reranker instances based on configuration.
"""

from typing import Dict, Any
from rerankers.base import BaseReranker
from rerankers.cross_encoder import CrossEncoderReranker
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class RerankerFactory:
    """Factory class for creating reranker instances."""
    
    _reranker_classes = {
        "cross_encoder": CrossEncoderReranker,
        "cross-encoder": CrossEncoderReranker,
    }
    
    @classmethod
    def create(cls, model: str = None, config: Dict[str, Any] = None) -> BaseReranker:
        """
        Create a reranker instance based on the model.
        
        Args:
            model: The reranker model name
            config: Optional configuration dictionary
            
        Returns:
            An instance of the specified reranker
        """
        settings = get_settings()
        
        if model is None:
            model = settings.RERANKER_MODEL.lower()
        
        if config is None:
            config = cls._get_config_for_model(model, settings)
        
        model = model.lower()
        
        if model not in cls._reranker_classes:
            raise ValueError(
                f"Unsupported reranker model: {model}. "
                f"Supported models: {list(cls._reranker_classes.keys())}"
            )
        
        logger.info(f"Creating reranker instance for model: {model}")
        
        reranker_class = cls._reranker_classes[model]
        reranker_instance = reranker_class(config)
        
        if not reranker_instance.validate_config():
            logger.warning(f"Configuration validation failed for model: {model}")
        
        return reranker_instance
    
    @classmethod
    def _get_config_for_model(cls, model: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific model from settings."""
        config = {
            "top_n": settings.TOP_K,
        }
        
        if model in ["cross_encoder", "cross-encoder"]:
            config.update({
                "model": "cross-encoder/ms-marco-MiniLM-L-6-v2",
            })
        
        return config
    
    @classmethod
    def register_model(cls, name: str, reranker_class: type) -> None:
        """
        Register a custom reranker model.
        
        Args:
            name: The model name
            reranker_class: The reranker class (must inherit from BaseReranker)
        """
        if not issubclass(reranker_class, BaseReranker):
            raise ValueError("Reranker class must inherit from BaseReranker")
        
        cls._reranker_classes[name.lower()] = reranker_class
        logger.info(f"Registered custom reranker model: {name}")
    
    @classmethod
    def get_supported_models(cls) -> list:
        """Get list of supported reranker models."""
        return list(cls._reranker_classes.keys())
