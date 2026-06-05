"""
Configuration management for RAG application.
Supports both YAML and environment variable configuration.
"""

import os
import yaml
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseSettings, Field
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Application
    APP_NAME: str = "RAG Backend"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = False
    LOG_LEVEL: str = "INFO"
    
    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    API_PREFIX: str = "/api/v1"
    
    # LLM Configuration
    LLM_PROVIDER: str = Field(default="openai", env="LLM_PROVIDER")
    MODEL_NAME: str = Field(default="gpt-4o", env="MODEL_NAME")
    TEMPERATURE: float = Field(default=0.7, env="TEMPERATURE")
    MAX_TOKENS: int = Field(default=2000, env="MAX_TOKENS")
    
    # OpenAI
    OPENAI_API_KEY: Optional[str] = Field(default=None, env="OPENAI_API_KEY")
    OPENAI_BASE_URL: Optional[str] = Field(default=None, env="OPENAI_BASE_URL")
    
    # Anthropic
    ANTHROPIC_API_KEY: Optional[str] = Field(default=None, env="ANTHROPIC_API_KEY")
    
    # Google Gemini
    GOOGLE_API_KEY: Optional[str] = Field(default=None, env="GOOGLE_API_KEY")
    
    # Ollama
    OLLAMA_BASE_URL: str = Field(default="http://localhost:11434", env="OLLAMA_BASE_URL")
    
    # Azure OpenAI
    AZURE_OPENAI_API_KEY: Optional[str] = Field(default=None, env="AZURE_OPENAI_API_KEY")
    AZURE_OPENAI_ENDPOINT: Optional[str] = Field(default=None, env="AZURE_OPENAI_ENDPOINT")
    AZURE_OPENAI_API_VERSION: str = Field(default="2024-02-15-preview", env="AZURE_OPENAI_API_VERSION")
    AZURE_OPENAI_DEPLOYMENT_NAME: Optional[str] = Field(default=None, env="AZURE_OPENAI_DEPLOYMENT_NAME")
    
    # AWS Bedrock
    AWS_ACCESS_KEY_ID: Optional[str] = Field(default=None, env="AWS_ACCESS_KEY_ID")
    AWS_SECRET_ACCESS_KEY: Optional[str] = Field(default=None, env="AWS_SECRET_ACCESS_KEY")
    AWS_REGION: str = Field(default="us-east-1", env="AWS_REGION")
    AWS_BEDROCK_MODEL_ID: Optional[str] = Field(default=None, env="AWS_BEDROCK_MODEL_ID")
    
    # Embedding Configuration
    EMBEDDING_PROVIDER: str = Field(default="sentence_transformers", env="EMBEDDING_PROVIDER")
    EMBEDDING_MODEL: str = Field(default="BAAI/bge-large-en-v1.5", env="EMBEDDING_MODEL")
    EMBEDDING_DIMENSION: int = Field(default=1024, env="EMBEDDING_DIMENSION")
    
    # Vector Database
    VECTOR_DB: str = Field(default="chromadb", env="VECTOR_DB")
    CHROMA_PERSIST_DIR: str = Field(default="./data/chromadb", env="CHROMA_PERSIST_DIR")
    
    # Qdrant
    QDRANT_URL: str = Field(default="http://localhost:6333", env="QDRANT_URL")
    QDRANT_API_KEY: Optional[str] = Field(default=None, env="QDRANT_API_KEY")
    
    # Pinecone
    PINECONE_API_KEY: Optional[str] = Field(default=None, env="PINECONE_API_KEY")
    PINECONE_ENVIRONMENT: Optional[str] = Field(default=None, env="PINECONE_ENVIRONMENT")
    PINECONE_INDEX: str = Field(default="rag-index", env="PINECONE_INDEX")
    
    # Weaviate
    WEAVIATE_URL: str = Field(default="http://localhost:8080", env="WEAVIATE_URL")
    WEAVIATE_API_KEY: Optional[str] = Field(default=None, env="WEAVIATE_API_KEY")
    
    # PostgreSQL + pgvector
    POSTGRES_HOST: str = Field(default="localhost", env="POSTGRES_HOST")
    POSTGRES_PORT: int = Field(default=5432, env="POSTGRES_PORT")
    POSTGRES_USER: str = Field(default="postgres", env="POSTGRES_USER")
    POSTGRES_PASSWORD: str = Field(default="postgres", env="POSTGRES_PASSWORD")
    POSTGRES_DATABASE: str = Field(default="rag_db", env="POSTGRES_DATABASE")
    
    # Chunking
    CHUNK_SIZE: int = Field(default=1000, env="CHUNK_SIZE")
    CHUNK_OVERLAP: int = Field(default=200, env="CHUNK_OVERLAP")
    CHUNKING_STRATEGY: str = Field(default="recursive", env="CHUNKING_STRATEGY")
    
    # Retrieval
    RETRIEVAL_STRATEGY: str = Field(default="similarity", env="RETRIEVAL_STRATEGY")
    TOP_K: int = Field(default=5, env="TOP_K")
    ENABLE_RERANKING: bool = Field(default=False, env="ENABLE_RERANKING")
    RERANKER_MODEL: str = Field(default="cross-encoder", env="RERANKER_MODEL")
    
    # Memory
    MEMORY_TYPE: str = Field(default="in_memory", env="MEMORY_TYPE")
    REDIS_URL: str = Field(default="redis://localhost:6379/0", env="REDIS_URL")
    MAX_HISTORY_LENGTH: int = Field(default=10, env="MAX_HISTORY_LENGTH")
    
    # Security
    JWT_SECRET_KEY: str = Field(default="your-secret-key-change-in-production", env="JWT_SECRET_KEY")
    JWT_ALGORITHM: str = Field(default="HS256", env="JWT_ALGORITHM")
    JWT_EXPIRATION_MINUTES: int = Field(default=60, env="JWT_EXPIRATION_MINUTES")
    API_KEY_HEADER: str = Field(default="X-API-Key", env="API_KEY_HEADER")
    ENABLE_RATE_LIMITING: bool = Field(default=True, env="ENABLE_RATE_LIMITING")
    RATE_LIMIT_PER_MINUTE: int = Field(default=60, env="RATE_LIMIT_PER_MINUTE")
    
    # Monitoring
    ENABLE_PROMETHEUS: bool = Field(default=False, env="ENABLE_PROMETHEUS")
    PROMETHEUS_PORT: int = Field(default=9090, env="PROMETHEUS_PORT")
    ENABLE_OPENTELEMETRY: bool = Field(default=False, env="ENABLE_OPENTELEMETRY")
    
    # Storage
    UPLOAD_DIR: str = Field(default="./uploads", env="UPLOAD_DIR")
    MAX_FILE_SIZE_MB: int = Field(default=50, env="MAX_FILE_SIZE_MB")
    
    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        case_sensitive = False


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


def load_yaml_config(config_path: str = "config/config.yaml") -> Dict[str, Any]:
    """Load configuration from YAML file."""
    config_file = Path(config_path)
    if config_file.exists():
        with open(config_file, 'r') as f:
            return yaml.safe_load(f)
    return {}


def get_config() -> Dict[str, Any]:
    """Get merged configuration from YAML and environment variables."""
    yaml_config = load_yaml_config()
    settings = get_settings()
    
    # Merge configurations (environment variables take precedence)
    config = yaml_config.copy()
    config.update({
        key: getattr(settings, key)
        for key in settings.__fields__.keys()
    })
    
    return config
