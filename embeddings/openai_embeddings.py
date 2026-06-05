"""
OpenAI embeddings implementation.
"""

from typing import List, Dict, Any

from embeddings.base import BaseEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIEmbeddings(BaseEmbedding):
    """OpenAI embeddings provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get("api_key")
        self.base_url = config.get("base_url")
        
        try:
            from openai import OpenAI
            self.client = OpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
        except ImportError:
            logger.error("OpenAI package not installed. Install with: pip install openai")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI embedding error: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        try:
            response = self.client.embeddings.create(
                model=self.model_name,
                input=texts,
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"OpenAI batch embedding error: {e}")
            raise
    
    async def embed_async(self, text: str) -> List[float]:
        """Generate embedding asynchronously."""
        try:
            from openai import AsyncOpenAI
            
            async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            
            response = await async_client.embeddings.create(
                model=self.model_name,
                input=text,
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"OpenAI async embedding error: {e}")
            raise
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.api_key:
            logger.warning("OpenAI API key not provided")
            return False
        return True
