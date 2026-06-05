"""
Base LLM interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class BaseLLM(ABC):
    """Abstract base class for LLM providers."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.model_name = config.get("model_name", "gpt-4o")
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens", 2000)
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from the LLM."""
        pass
    
    @abstractmethod
    def generate_stream(self, prompt: str, **kwargs):
        """Generate a streaming response from the LLM."""
        pass
    
    @abstractmethod
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously."""
        pass
    
    @abstractmethod
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        pass
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return True
