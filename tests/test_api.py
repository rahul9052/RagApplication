"""
Tests for API endpoints.
"""

import pytest
from fastapi.testclient import TestClient
from api.main import app


client = TestClient(app)


def test_root_endpoint():
    """Test root endpoint."""
    response = client.get("/")
    assert response.status_code == 200
    assert "name" in response.json()


def test_health_endpoint():
    """Test health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_list_documents():
    """Test list documents endpoint."""
    response = client.get("/api/v1/documents")
    assert response.status_code == 200
    assert "total_count" in response.json()
