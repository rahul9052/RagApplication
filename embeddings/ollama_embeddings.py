"""
Ollama embeddings implementation.
"""

from typing import List, Dict, Any

from embeddings.base import BaseEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class OllamaEmbeddings(BaseEmbedding):
    """Ollama embeddings provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.base_url = config.get("base_url", "http://localhost:11434")
        
        try:
            from ollama import Client
            self.client = Client(host=self.base_url)
        except ImportError:
            logger.error("Ollama package not installed. Install with: pip install ollama")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Ollama client: {e}")
            raise
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = self.client.embeddings(model=self.model_name, prompt=text)
            return response["embedding"]
        except Exception as e:
            logger.error(f"Ollama embedding error: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = []
        for text in texts:
            embedding = self.embed(text)
            embeddings.append(embedding)
        return embeddings
    
    async def embed_async(self, text: str) -> List[float]:
        """Generate embedding asynchronously."""
        try:
            import aiohttp
            import json
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/embeddings",
                    json={
                        "model": self.model_name,
                        "prompt": text,
                    }
                ) as response:
                    result = await response.json()
                    return result.get("embedding", [])
        except Exception as e:
            logger.error(f"Ollama async embedding error: {e}")
            raise
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return True
