"""
Google Gemini LLM implementation.
"""

from typing import List, Dict, Any, Optional, Iterator

from llms.base import BaseLLM
from utils.logger import get_logger

logger = get_logger(__name__)


class GoogleLLM(BaseLLM):
    """Google Gemini LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.api_key = config.get("api_key")
        
        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self.model = genai.GenerativeModel(self.model_name)
        except ImportError:
            logger.error("Google Generative AI package not installed. Install with: pip install google-generativeai")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Google client: {e}")
            raise
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from Google Gemini."""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": kwargs.get("temperature", self.temperature),
                    "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
                }
            )
            return response.text
        except Exception as e:
            logger.error(f"Google generation error: {e}")
            raise
    
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generate a streaming response from Google Gemini."""
        try:
            response = self.model.generate_content(
                prompt,
                generation_config={
                    "temperature": kwargs.get("temperature", self.temperature),
                    "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
                },
                stream=True
            )
            
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            logger.error(f"Google streaming error: {e}")
            raise
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously from Google Gemini."""
        try:
            response = await self.model.generate_content_async(
                prompt,
                generation_config={
                    "temperature": kwargs.get("temperature", self.temperature),
                    "max_output_tokens": kwargs.get("max_tokens", self.max_tokens),
                }
            )
            return response.text
        except Exception as e:
            logger.error(f"Google async generation error: {e}")
            raise
    
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        # Approximate token count
        return len(text.split())
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.api_key:
            logger.warning("Google API key not provided")
            return False
        return True
