"""
Embedding Factory for creating embedding instances based on configuration.
"""

from typing import Dict, Any
from embeddings.base import BaseEmbedding
from embeddings.openai_embeddings import OpenAIEmbeddings
from embeddings.sentence_transformer_embeddings import SentenceTransformerEmbeddings
from embeddings.huggingface_embeddings import HuggingFaceEmbeddings
from embeddings.ollama_embeddings import OllamaEmbeddings
from embeddings.bedrock_embeddings import BedrockEmbeddings
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class EmbeddingFactory:
    """Factory class for creating embedding instances."""
    
    _embedding_classes = {
        "openai": OpenAIEmbeddings,
        "huggingface": HuggingFaceEmbeddings,
        "sentence_transformers": SentenceTransformerEmbeddings,
        "sentence-transformers": SentenceTransformerEmbeddings,
        "ollama": OllamaEmbeddings,
        "bedrock": BedrockEmbeddings,
    }
    
    @classmethod
    def create(cls, provider: str = None, config: Dict[str, Any] = None) -> BaseEmbedding:
        """
        Create an embedding instance based on the provider.
        
        Args:
            provider: The embedding provider name (e.g., 'openai', 'sentence_transformers')
            config: Optional configuration dictionary
            
        Returns:
            An instance of the specified embedding provider
        """
        settings = get_settings()
        
        if provider is None:
            provider = settings.EMBEDDING_PROVIDER.lower()
        
        if config is None:
            config = cls._get_config_for_provider(provider, settings)
        
        provider = provider.lower()
        
        if provider not in cls._embedding_classes:
            raise ValueError(
                f"Unsupported embedding provider: {provider}. "
                f"Supported providers: {list(cls._embedding_classes.keys())}"
            )
        
        logger.info(f"Creating embedding instance for provider: {provider}")
        
        embedding_class = cls._embedding_classes[provider]
        embedding_instance = embedding_class(config)
        
        if not embedding_instance.validate_config():
            logger.warning(f"Configuration validation failed for provider: {provider}")
        
        return embedding_instance
    
    @classmethod
    def _get_config_for_provider(cls, provider: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific provider from settings."""
        config = {
            "model": settings.EMBEDDING_MODEL,
            "dimension": settings.EMBEDDING_DIMENSION,
        }
        
        if provider == "openai":
            config.update({
                "api_key": settings.OPENAI_API_KEY,
                "base_url": settings.OPENAI_BASE_URL,
            })
        elif provider in ["huggingface", "sentence_transformers", "sentence-transformers"]:
            config.update({
                "device": "cpu",  # Can be set to "cuda" if GPU is available
            })
        elif provider == "ollama":
            config.update({
                "base_url": settings.OLLAMA_BASE_URL,
            })
        elif provider == "bedrock":
            config.update({
                "aws_access_key_id": settings.AWS_ACCESS_KEY_ID,
                "aws_secret_access_key": settings.AWS_SECRET_ACCESS_KEY,
                "aws_region": settings.AWS_REGION,
            })
        
        return config
    
    @classmethod
    def register_provider(cls, name: str, embedding_class: type) -> None:
        """
        Register a custom embedding provider.
        
        Args:
            name: The provider name
            embedding_class: The embedding class (must inherit from BaseEmbedding)
        """
        if not issubclass(embedding_class, BaseEmbedding):
            raise ValueError("Embedding class must inherit from BaseEmbedding")
        
        cls._embedding_classes[name.lower()] = embedding_class
        logger.info(f"Registered custom embedding provider: {name}")
    
    @classmethod
    def get_supported_providers(cls) -> list:
        """Get list of supported embedding providers."""
        return list(cls._embedding_classes.keys())
