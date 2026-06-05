"""
OpenAI LLM implementation.
"""

from typing import List, Dict, Any, Optional, Iterator
import tiktoken

from llms.base import BaseLLM
from utils.logger import get_logger

logger = get_logger(__name__)


class OpenAILLM(BaseLLM):
    """OpenAI LLM provider."""
    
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
            self.encoding = tiktoken.encoding_for_model(self.model_name)
        except ImportError:
            logger.error("OpenAI package not installed. Install with: pip install openai")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize OpenAI client: {e}")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from OpenAI."""
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI generation error: {e}")
            raise
    
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generate a streaming response from OpenAI."""
        try:
            stream = self.client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"OpenAI streaming error: {e}")
            raise
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously from OpenAI."""
        try:
            from openai import AsyncOpenAI
            
            async_client = AsyncOpenAI(
                api_key=self.api_key,
                base_url=self.base_url,
            )
            
            response = await async_client.chat.completions.create(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"OpenAI async generation error: {e}")
            raise
    
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        try:
            return len(self.encoding.encode(text))
        except Exception:
            # Fallback to approximate count
            return len(text.split())
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.api_key:
            logger.warning("OpenAI API key not provided")
            return False
        return True
