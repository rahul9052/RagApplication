"""
Base memory interface and abstract class.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional


class Message:
    """Represents a conversation message."""
    
    def __init__(
        self,
        role: str,
        content: str,
        timestamp: str,
        metadata: Optional[Dict[str, Any]] = None,
    ):
        self.role = role
        self.content = content
        self.timestamp = timestamp
        self.metadata = metadata or {}
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "metadata": self.metadata,
        }


class BaseMemory(ABC):
    """Abstract base class for memory implementations."""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_history_length = config.get("max_history_length", 10)
    
    @abstractmethod
    def add_message(self, message: Message) -> None:
        """Add a message to memory."""
        pass
    
    @abstractmethod
    def get_messages(self, session_id: str) -> List[Message]:
        """Get all messages for a session."""
        pass
    
    @abstractmethod
    def clear_session(self, session_id: str) -> None:
        """Clear all messages for a session."""
        pass
    
    @abstractmethod
    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get conversation history in LLM format."""
        pass
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return self.max_history_length > 0
