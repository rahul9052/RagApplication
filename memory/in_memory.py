"""
In-memory conversation memory.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime
from collections import defaultdict

from memory.base import BaseMemory, Message
from utils.logger import get_logger

logger = get_logger(__name__)


class InMemoryMemory(BaseMemory):
    """In-memory conversation storage."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.sessions: Dict[str, List[Message]] = defaultdict(list)
    
    def add_message(self, message: Message) -> None:
        """Add a message to memory."""
        session_id = message.metadata.get("session_id", "default")
        
        self.sessions[session_id].append(message)
        
        # Trim to max length
        if len(self.sessions[session_id]) > self.max_history_length:
            self.sessions[session_id] = self.sessions[session_id][-self.max_history_length:]
        
        logger.debug(f"Added message to session {session_id}")
    
    def get_messages(self, session_id: str) -> List[Message]:
        """Get all messages for a session."""
        return self.sessions.get(session_id, [])
    
    def clear_session(self, session_id: str) -> None:
        """Clear all messages for a session."""
        if session_id in self.sessions:
            del self.sessions[session_id]
            logger.info(f"Cleared session {session_id}")
    
    def get_history(self, session_id: str) -> List[Dict[str, Any]]:
        """Get conversation history in LLM format."""
        messages = self.get_messages(session_id)
        return [msg.to_dict() for msg in messages]
