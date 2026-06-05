"""
LLM Factory for creating LLM instances based on configuration.
"""

from typing import Dict, Any
from llms.base import BaseLLM
from llms.openai_llm import OpenAILLM
from llms.anthropic_llm import AnthropicLLM
from llms.google_llm import GoogleLLM
from llms.ollama_llm import OllamaLLM
from llms.azure_llm import AzureOpenAILLM
from llms.bedrock_llm import BedrockLLM
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class LLMFactory:
    """Factory class for creating LLM instances."""
    
    _llm_classes = {
        "openai": OpenAILLM,
        "anthropic": AnthropicLLM,
        "google": GoogleLLM,
        "ollama": OllamaLLM,
        "azure": AzureOpenAILLM,
        "bedrock": BedrockLLM,
    }
    
    @classmethod
    def create(cls, provider: str = None, config: Dict[str, Any] = None) -> BaseLLM:
        """
        Create an LLM instance based on the provider.
        
        Args:
            provider: The LLM provider name (e.g., 'openai', 'anthropic')
            config: Optional configuration dictionary
            
        Returns:
            An instance of the specified LLM provider
        """
        settings = get_settings()
        
        if provider is None:
            provider = settings.LLM_PROVIDER.lower()
        
        if config is None:
            config = cls._get_config_for_provider(provider, settings)
        
        provider = provider.lower()
        
        if provider not in cls._llm_classes:
            raise ValueError(
                f"Unsupported LLM provider: {provider}. "
                f"Supported providers: {list(cls._llm_classes.keys())}"
            )
        
        logger.info(f"Creating LLM instance for provider: {provider}")
        
        llm_class = cls._llm_classes[provider]
        llm_instance = llm_class(config)
        
        if not llm_instance.validate_config():
            logger.warning(f"Configuration validation failed for provider: {provider}")
        
        return llm_instance
    
    @classmethod
    def _get_config_for_provider(cls, provider: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific provider from settings."""
        config = {
            "model_name": settings.MODEL_NAME,
            "temperature": settings.TEMPERATURE,
            "max_tokens": settings.MAX_TOKENS,
        }
        
        if provider == "openai":
            config.update({
                "api_key": settings.OPENAI_API_KEY,
                "base_url": settings.OPENAI_BASE_URL,
            })
        elif provider == "anthropic":
            config.update({
                "api_key": settings.ANTHROPIC_API_KEY,
            })
        elif provider == "google":
            config.update({
                "api_key": settings.GOOGLE_API_KEY,
            })
        elif provider == "ollama":
            config.update({
                "base_url": settings.OLLAMA_BASE_URL,
            })
        elif provider == "azure":
            config.update({
                "api_key": settings.AZURE_OPENAI_API_KEY,
                "endpoint": settings.AZURE_OPENAI_ENDPOINT,
                "api_version": settings.AZURE_OPENAI_API_VERSION,
                "deployment_name": settings.AZURE_OPENAI_DEPLOYMENT_NAME,
            })
        elif provider == "bedrock":
            config.update({
                "aws_access_key_id": settings.AWS_ACCESS_KEY_ID,
                "aws_secret_access_key": settings.AWS_SECRET_ACCESS_KEY,
                "aws_region": settings.AWS_REGION,
                "model_id": settings.AWS_BEDROCK_MODEL_ID,
            })
        
        return config
    
    @classmethod
    def register_provider(cls, name: str, llm_class: type) -> None:
        """
        Register a custom LLM provider.
        
        Args:
            name: The provider name
            llm_class: The LLM class (must inherit from BaseLLM)
        """
        if not issubclass(llm_class, BaseLLM):
            raise ValueError("LLM class must inherit from BaseLLM")
        
        cls._llm_classes[name.lower()] = llm_class
        logger.info(f"Registered custom LLM provider: {name}")
    
    @classmethod
    def get_supported_providers(cls) -> list:
        """Get list of supported LLM providers."""
        return list(cls._llm_classes.keys())
