"""
Vector Store Factory for creating vector store instances based on configuration.
"""

from typing import Dict, Any
from vectordb.base import BaseVectorStore
from vectordb.chromadb_store import ChromaDBStore
from vectordb.qdrant_store import QdrantStore
from vectordb.faiss_store import FAISSStore
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class VectorStoreFactory:
    """Factory class for creating vector store instances."""
    
    _store_classes = {
        "chromadb": ChromaDBStore,
        "chroma": ChromaDBStore,
        "qdrant": QdrantStore,
        "faiss": FAISSStore,
    }
    
    @classmethod
    def create(cls, provider: str = None, config: Dict[str, Any] = None) -> BaseVectorStore:
        """
        Create a vector store instance based on the provider.
        
        Args:
            provider: The vector store provider name (e.g., 'chromadb', 'qdrant', 'faiss')
            config: Optional configuration dictionary
            
        Returns:
            An instance of the specified vector store provider
        """
        settings = get_settings()
        
        if provider is None:
            provider = settings.VECTOR_DB.lower()
        
        if config is None:
            config = cls._get_config_for_provider(provider, settings)
        
        provider = provider.lower()
        
        if provider not in cls._store_classes:
            raise ValueError(
                f"Unsupported vector store provider: {provider}. "
                f"Supported providers: {list(cls._store_classes.keys())}"
            )
        
        logger.info(f"Creating vector store instance for provider: {provider}")
        
        store_class = cls._store_classes[provider]
        store_instance = store_class(config)
        
        if not store_instance.validate_config():
            logger.warning(f"Configuration validation failed for provider: {provider}")
        
        return store_instance
    
    @classmethod
    def _get_config_for_provider(cls, provider: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific provider from settings."""
        config = {
            "collection_name": "rag_documents",
            "dimension": settings.EMBEDDING_DIMENSION,
        }
        
        if provider in ["chromadb", "chroma"]:
            config.update({
                "persist_dir": settings.CHROMA_PERSIST_DIR,
            })
        elif provider == "qdrant":
            config.update({
                "url": settings.QDRANT_URL,
                "api_key": settings.QDRANT_API_KEY,
                "dimension": settings.EMBEDDING_DIMENSION,
            })
        elif provider == "faiss":
            config.update({
                "index_path": "./data/faiss_index",
                "dimension": settings.EMBEDDING_DIMENSION,
            })
        
        return config
    
    @classmethod
    def register_provider(cls, name: str, store_class: type) -> None:
        """
        Register a custom vector store provider.
        
        Args:
            name: The provider name
            store_class: The vector store class (must inherit from BaseVectorStore)
        """
        if not issubclass(store_class, BaseVectorStore):
            raise ValueError("Vector store class must inherit from BaseVectorStore")
        
        cls._store_classes[name.lower()] = store_class
        logger.info(f"Registered custom vector store provider: {name}")
    
    @classmethod
    def get_supported_providers(cls) -> list:
        """Get list of supported vector store providers."""
        return list(cls._store_classes.keys())
