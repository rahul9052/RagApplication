"""
Anthropic Claude LLM implementation.
"""

from typing import List, Dict, Any, Optional, Iterator

from llms.base import BaseLLM
from utils.logger import get_logger

logger = get_logger(__name__)


class AnthropicLLM(BaseLLM):
    """Anthropic Claude LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get("api_key")
        
        try:
            from anthropic import Anthropic
            self.client = Anthropic(api_key=self.api_key)
        except ImportError:
            logger.error("Anthropic package not installed. Install with: pip install anthropic")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Anthropic client: {e}")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Anthropic."""
        try:
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                temperature=kwargs.get("temperature", self.temperature),
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Anthropic generation error: {e}")
            raise
    
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generate a streaming response from Anthropic."""
        try:
            with self.client.messages.stream(
                model=self.model_name,
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                temperature=kwargs.get("temperature", self.temperature),
                messages=[{"role": "user", "content": prompt}],
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            logger.error(f"Anthropic streaming error: {e}")
            raise
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously from Anthropic."""
        try:
            from anthropic import AsyncAnthropic
            
            async_client = AsyncAnthropic(api_key=self.api_key)
            
            response = await async_client.messages.create(
                model=self.model_name,
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                temperature=kwargs.get("temperature", self.temperature),
                messages=[{"role": "user", "content": prompt}],
            )
            return response.content[0].text
        except Exception as e:
            logger.error(f"Anthropic async generation error: {e}")
            raise
    
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        # Approximate token count for Claude
        return len(text.split()) * 4 // 3
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.api_key:
            logger.warning("Anthropic API key not provided")
            return False
        return True
