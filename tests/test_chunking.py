"""
Tests for chunking strategies.
"""

import pytest
from chunking.recursive_chunker import RecursiveChunker
from chunking.token_chunker import TokenChunker


def test_recursive_chunker():
    """Test recursive chunker."""
    config = {"chunk_size": 100, "chunk_overlap": 20}
    chunker = RecursiveChunker(config)
    
    text = "This is a test. " * 50
    chunks = chunker.chunk(text, "test_doc")
    
    assert len(chunks) > 0
    assert all(chunk.text for chunk in chunks)
    assert all(chunk.chunk_id for chunk in chunks)


def test_token_chunker():
    """Test token-based chunker."""
    config = {"chunk_size": 50, "chunk_overlap": 10}
    chunker = TokenChunker(config)
    
    text = "This is a test. " * 50
    chunks = chunker.chunk(text, "test_doc")
    
    assert len(chunks) > 0
    assert all(chunk.text for chunk in chunks)


def test_chunker_validation():
    """Test chunker configuration validation."""
    config = {"chunk_size": -100, "chunk_overlap": 20}
    chunker = RecursiveChunker(config)
    
    assert not chunker.validate_config()
