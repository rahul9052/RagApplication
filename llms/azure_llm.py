"""
Azure OpenAI LLM implementation.
"""

from typing import List, Dict, Any, Optional, Iterator
import tiktoken

from llms.base import BaseLLM
from utils.logger import get_logger

logger = get_logger(__name__)


class AzureOpenAILLM(BaseLLM):
    """Azure OpenAI LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get("api_key")
        self.endpoint = config.get("endpoint")
        self.api_version = config.get("api_version", "2024-02-15-preview")
        self.deployment_name = config.get("deployment_name")
        
        try:
            from openai import AzureOpenAI
            self.client = AzureOpenAI(
                api_key=self.api_key,
                api_version=self.api_version,
                azure_endpoint=self.endpoint,
            )
            self.encoding = tiktoken.encoding_for_model(self.model_name)
        except ImportError:
            logger.error("OpenAI package not installed. Install with: pip install openai")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Azure OpenAI client: {e}")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Azure OpenAI."""
        try:
            model = self.deployment_name or self.model_name
            response = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Azure OpenAI generation error: {e}")
            raise
    
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generate a streaming response from Azure OpenAI."""
        try:
            model = self.deployment_name or self.model_name
            stream = self.client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
                stream=True,
            )
            
            for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            logger.error(f"Azure OpenAI streaming error: {e}")
            raise
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously from Azure OpenAI."""
        try:
            from openai import AsyncAzureOpenAI
            
            async_client = AsyncAzureOpenAI(
                api_key=self.api_key,
                api_version=self.api_version,
                azure_endpoint=self.endpoint,
            )
            
            model = self.deployment_name or self.model_name
            response = await async_client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=kwargs.get("temperature", self.temperature),
                max_tokens=kwargs.get("max_tokens", self.max_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Azure OpenAI async generation error: {e}")
            raise
    
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        try:
            return len(self.encoding.encode(text))
        except Exception:
            return len(text.split())
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.api_key or not self.endpoint:
            logger.warning("Azure OpenAI API key or endpoint not provided")
            return False
        return True
