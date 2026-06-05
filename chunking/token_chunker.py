"""
Token-based chunker.
"""

from typing import List, Dict, Any

from chunking.base import BaseChunker, Chunk
from utils.logger import get_logger
from utils.helpers import generate_chunk_id

logger = get_logger(__name__)


class TokenChunker(BaseChunker):
    """Token-based chunker that splits by token count."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.encoding_name = config.get("encoding", "cl100k_base")  # GPT-4 encoding
        
        try:
            import tiktoken
            self.encoding = tiktoken.get_encoding(self.encoding_name)
        except ImportError:
            logger.warning("tiktoken not installed, using approximate token count")
            self.encoding = None
    
    def chunk(self, text: str, document_id: str) -> List[Chunk]:
        """
        Chunk text by token count.
        
        Args:
            text: The text to chunk
            document_id: The document ID for metadata
            
        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        if self.encoding:
            chunks = self._chunk_with_encoding(text, document_id)
        else:
            chunks = self._chunk_approximate(text, document_id)
        
        logger.info(f"Created {len(chunks)} chunks using token chunking")
        return chunks
    
    def _chunk_with_encoding(self, text: str, document_id: str) -> List[Chunk]:
        """Chunk using tiktoken encoding."""
        tokens = self.encoding.encode(text)
        chunks = []
        chunk_index = 0
        
        for i in range(0, len(tokens), self.chunk_size - self.chunk_overlap):
            chunk_tokens = tokens[i:i + self.chunk_size]
            chunk_text = self.encoding.decode(chunk_tokens)
            
            chunk = Chunk(
                text=chunk_text.strip(),
                chunk_id=generate_chunk_id(document_id, chunk_index),
                metadata={
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "chunk_strategy": "token",
                    "token_count": len(chunk_tokens),
                },
            )
            chunks.append(chunk)
            chunk_index += 1
        
        return chunks
    
    def _chunk_approximate(self, text: str, document_id: str) -> List[Chunk]:
        """Chunk using approximate token count (1 token ≈ 4 characters)."""
        chunks = []
        chunk_index = 0
        char_chunk_size = self.chunk_size * 4
        char_overlap = self.chunk_overlap * 4
        
        for i in range(0, len(text), char_chunk_size - char_overlap):
            chunk_text = text[i:i + char_chunk_size]
            
            chunk = Chunk(
                text=chunk_text.strip(),
                chunk_id=generate_chunk_id(document_id, chunk_index),
                metadata={
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "chunk_strategy": "token",
                    "token_count": len(chunk_text) // 4,  # Approximate
                },
            )
            chunks.append(chunk)
            chunk_index += 1
        
        return chunks
