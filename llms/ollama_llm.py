"""
Ollama LLM implementation.
"""

from typing import List, Dict, Any, Optional, Iterator

from llms.base import BaseLLM
from utils.logger import get_logger

logger = get_logger(__name__)


class OllamaLLM(BaseLLM):
    """Ollama LLM provider."""
    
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
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Ollama."""
        try:
            response = self.client.generate(
                model=self.model_name,
                prompt=prompt,
                options={
                    "temperature": kwargs.get("temperature", self.temperature),
                    "num_predict": kwargs.get("max_tokens", self.max_tokens),
                }
            )
            return response["response"]
        except Exception as e:
            logger.error(f"Ollama generation error: {e}")
            raise
    
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generate a streaming response from Ollama."""
        try:
            for response in self.client.generate(
                model=self.model_name,
                prompt=prompt,
                options={
                    "temperature": kwargs.get("temperature", self.temperature),
                    "num_predict": kwargs.get("max_tokens", self.max_tokens),
                },
                stream=True
            ):
                if response.get("response"):
                    yield response["response"]
        except Exception as e:
            logger.error(f"Ollama streaming error: {e}")
            raise
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously from Ollama."""
        try:
            import aiohttp
            import json
            
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    f"{self.base_url}/api/generate",
                    json={
                        "model": self.model_name,
                        "prompt": prompt,
                        "options": {
                            "temperature": kwargs.get("temperature", self.temperature),
                            "num_predict": kwargs.get("max_tokens", self.max_tokens),
                        }
                    }
                ) as response:
                    result = await response.json()
                    return result.get("response", "")
        except Exception as e:
            logger.error(f"Ollama async generation error: {e}")
            raise
    
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        # Approximate token count
        return len(text.split())
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        # Ollama doesn't require API key
        return True
