"""
Tests for factory classes.
"""

import pytest
from llms.factory import LLMFactory
from embeddings.factory import EmbeddingFactory
from vectordb.factory import VectorStoreFactory
from chunking.factory import ChunkerFactory
from retrievers.factory import RetrieverFactory


def test_llm_factory_supported_providers():
    """Test that LLM factory returns supported providers."""
    providers = LLMFactory.get_supported_providers()
    assert "openai" in providers
    assert "anthropic" in providers
    assert "ollama" in providers


def test_embedding_factory_supported_providers():
    """Test that Embedding factory returns supported providers."""
    providers = EmbeddingFactory.get_supported_providers()
    assert "openai" in providers
    assert "sentence_transformers" in providers


def test_vector_store_factory_supported_providers():
    """Test that Vector Store factory returns supported providers."""
    providers = VectorStoreFactory.get_supported_providers()
    assert "chromadb" in providers
    assert "qdrant" in providers
    assert "faiss" in providers


def test_chunker_factory_supported_strategies():
    """Test that Chunker factory returns supported strategies."""
    strategies = ChunkerFactory.get_supported_strategies()
    assert "recursive" in strategies
    assert "token" in strategies
    assert "semantic" in strategies


def test_retriever_factory_supported_strategies():
    """Test that Retriever factory returns supported strategies."""
    strategies = RetrieverFactory.get_supported_strategies()
    assert "similarity" in strategies
    assert "mmr" in strategies
    assert "hybrid" in strategies
