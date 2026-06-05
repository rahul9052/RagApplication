"""
Recursive character/text chunker.
"""

from typing import List, Dict, Any

from chunking.base import BaseChunker, Chunk
from utils.logger import get_logger
from utils.helpers import generate_chunk_id

logger = get_logger(__name__)


class RecursiveChunker(BaseChunker):
    """Recursive chunker that splits text hierarchically."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        # Define separators in order of preference
        self.separators = config.get(
            "separators",
            ["\n\n", "\n", ". ", " ", ""]
        )
    
    def chunk(self, text: str, document_id: str) -> List[Chunk]:
        """
        Chunk text using recursive character splitting.
        
        Args:
            text: The text to chunk
            document_id: The document ID for metadata
            
        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        chunks = []
        self._recursive_split(text, self.separators, chunks, document_id)
        
        logger.info(f"Created {len(chunks)} chunks using recursive chunking")
        return chunks
    
    def _recursive_split(
        self,
        text: str,
        separators: List[str],
        chunks: List[Chunk],
        document_id: str,
        chunk_index: int = 0,
    ) -> None:
        """Recursively split text using separators."""
        # If text is short enough, add as a chunk
        if len(text) <= self.chunk_size:
            chunk = Chunk(
                text=text.strip(),
                chunk_id=generate_chunk_id(document_id, chunk_index),
                metadata={
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "chunk_strategy": "recursive",
                },
            )
            chunks.append(chunk)
            return
        
        # Try to split using the current separator
        separator = separators[0]
        
        if separator:
            # Split by separator
            splits = text.split(separator)
            
            # If splitting produced only one piece, try next separator
            if len(splits) == 1:
                if len(separators) > 1:
                    self._recursive_split(
                        text,
                        separators[1:],
                        chunks,
                        document_id,
                        chunk_index,
                    )
                else:
                    # Last resort: force split by chunk_size
                    self._force_split(text, chunks, document_id, chunk_index)
                return
            
            # Build chunks from splits
            current_chunk = ""
            for split in splits:
                split = split + separator  # Add back the separator
                
                # If adding this split would exceed chunk size
                if len(current_chunk) + len(split) > self.chunk_size and current_chunk:
                    # Add current chunk
                    chunk = Chunk(
                        text=current_chunk.strip(),
                        chunk_id=generate_chunk_id(document_id, chunk_index),
                        metadata={
                            "document_id": document_id,
                            "chunk_index": chunk_index,
                            "chunk_strategy": "recursive",
                        },
                    )
                    chunks.append(chunk)
                    chunk_index += 1
                    
                    # Start new chunk with overlap
                    if self.chunk_overlap > 0:
                        words = current_chunk.split()
                        overlap_words = words[-(self.chunk_overlap // 10):]  # Approximate
                        current_chunk = " ".join(overlap_words) + split
                    else:
                        current_chunk = split
                else:
                    current_chunk += split
            
            # Add remaining text
            if current_chunk.strip():
                chunk = Chunk(
                    text=current_chunk.strip(),
                    chunk_id=generate_chunk_id(document_id, chunk_index),
                    metadata={
                        "document_id": document_id,
                        "chunk_index": chunk_index,
                        "chunk_strategy": "recursive",
                    },
                )
                chunks.append(chunk)
        else:
            # No separators left, force split
            self._force_split(text, chunks, document_id, chunk_index)
    
    def _force_split(
        self,
        text: str,
        chunks: List[Chunk],
        document_id: str,
        chunk_index: int,
    ) -> None:
        """Force split text by chunk size."""
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk_text = text[i:i + self.chunk_size]
            chunk = Chunk(
                text=chunk_text.strip(),
                chunk_id=generate_chunk_id(document_id, chunk_index),
                metadata={
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "chunk_strategy": "recursive",
                },
            )
            chunks.append(chunk)
            chunk_index += 1
