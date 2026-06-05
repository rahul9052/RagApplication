"""
Memory Factory for creating memory instances based on configuration.
"""

from typing import Dict, Any
from memory.base import BaseMemory
from memory.in_memory import InMemoryMemory
from config.settings import get_settings
from utils.logger import get_logger

logger = get_logger(__name__)


class MemoryFactory:
    """Factory class for creating memory instances."""
    
    _memory_classes = {
        "in_memory": InMemoryMemory,
        "in-memory": InMemoryMemory,
    }
    
    @classmethod
    def create(cls, memory_type: str = None, config: Dict[str, Any] = None) -> BaseMemory:
        """
        Create a memory instance based on the type.
        
        Args:
            memory_type: The memory type (e.g., 'in_memory', 'redis', 'postgres')
            config: Optional configuration dictionary
            
        Returns:
            An instance of the specified memory
        """
        settings = get_settings()
        
        if memory_type is None:
            memory_type = settings.MEMORY_TYPE.lower()
        
        if config is None:
            config = cls._get_config_for_type(memory_type, settings)
        
        memory_type = memory_type.lower()
        
        if memory_type not in cls._memory_classes:
            raise ValueError(
                f"Unsupported memory type: {memory_type}. "
                f"Supported types: {list(cls._memory_classes.keys())}"
            )
        
        logger.info(f"Creating memory instance for type: {memory_type}")
        
        memory_class = cls._memory_classes[memory_type]
        memory_instance = memory_class(config)
        
        if not memory_instance.validate_config():
            logger.warning(f"Configuration validation failed for type: {memory_type}")
        
        return memory_instance
    
    @classmethod
    def _get_config_for_type(cls, memory_type: str, settings) -> Dict[str, Any]:
        """Get configuration for a specific type from settings."""
        config = {
            "max_history_length": settings.MAX_HISTORY_LENGTH,
        }
        
        if memory_type in ["in_memory", "in-memory"]:
            pass  # No additional config needed
        elif memory_type == "redis":
            config.update({
                "redis_url": settings.REDIS_URL,
            })
        elif memory_type == "postgres":
            config.update({
                "postgres_host": settings.POSTGRES_HOST,
                "postgres_port": settings.POSTGRES_PORT,
                "postgres_user": settings.POSTGRES_USER,
                "postgres_password": settings.POSTGRES_PASSWORD,
                "postgres_database": settings.POSTGRES_DATABASE,
            })
        
        return config
    
    @classmethod
    def register_type(cls, name: str, memory_class: type) -> None:
        """
        Register a custom memory type.
        
        Args:
            name: The memory type name
            memory_class: The memory class (must inherit from BaseMemory)
        """
        if not issubclass(memory_class, BaseMemory):
            raise ValueError("Memory class must inherit from BaseMemory")
        
        cls._memory_classes[name.lower()] = memory_class
        logger.info(f"Registered custom memory type: {name}")
    
    @classmethod
    def get_supported_types(cls) -> list:
        """Get list of supported memory types."""
        return list(cls._memory_classes.keys())
