"""
Pytest configuration and fixtures.
"""

import pytest
import os
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


@pytest.fixture
def sample_text():
    """Sample text for testing."""
    return "This is a sample document for testing the RAG system. " * 50


@pytest.fixture
def sample_config():
    """Sample configuration for testing."""
    return {
        "chunk_size": 100,
        "chunk_overlap": 20,
        "top_k": 5,
    }
