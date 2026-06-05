"""
Semantic chunker using sentence embeddings.
"""

from typing import List, Dict, Any
import numpy as np

from chunking.base import BaseChunker, Chunk
from utils.logger import get_logger
from utils.helpers import generate_chunk_id

logger = get_logger(__name__)


class SemanticChunker(BaseChunker):
    """Semantic chunker that splits based on semantic similarity."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.embedding_model = config.get("embedding_model", "all-MiniLM-L6-v2")
        self.similarity_threshold = config.get("similarity_threshold", 0.7)
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.embedding_model)
        except ImportError:
            logger.error("sentence-transformers not installed. Install with: pip install sentence-transformers")
            raise
    
    def chunk(self, text: str, document_id: str) -> List[Chunk]:
        """
        Chunk text based on semantic similarity.
        
        Args:
            text: The text to chunk
            document_id: The document ID for metadata
            
        Returns:
            List of Chunk objects
        """
        if not text:
            return []
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        if len(sentences) <= 1:
            # Single sentence, return as is
            chunk = Chunk(
                text=text.strip(),
                chunk_id=generate_chunk_id(document_id, 0),
                metadata={
                    "document_id": document_id,
                    "chunk_index": 0,
                    "chunk_strategy": "semantic",
                },
            )
            return [chunk]
        
        # Get embeddings for sentences
        embeddings = self.model.encode(sentences)
        
        # Calculate similarities and find breakpoints
        breakpoints = self._find_breakpoints(embeddings)
        
        # Create chunks based on breakpoints
        chunks = self._create_chunks(sentences, breakpoints, document_id)
        
        logger.info(f"Created {len(chunks)} chunks using semantic chunking")
        return chunks
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences."""
        import re
        
        # Simple sentence splitting
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _find_breakpoints(self, embeddings: np.ndarray) -> List[int]:
        """Find breakpoints based on semantic similarity."""
        breakpoints = []
        
        for i in range(1, len(embeddings)):
            # Calculate cosine similarity
            similarity = np.dot(embeddings[i-1], embeddings[i]) / (
                np.linalg.norm(embeddings[i-1]) * np.linalg.norm(embeddings[i])
            )
            
            # If similarity is below threshold, it's a breakpoint
            if similarity < self.similarity_threshold:
                breakpoints.append(i)
        
        return breakpoints
    
    def _create_chunks(
        self,
        sentences: List[str],
        breakpoints: List[int],
        document_id: str,
    ) -> List[Chunk]:
        """Create chunks from sentences and breakpoints."""
        chunks = []
        chunk_index = 0
        
        start = 0
        for end in breakpoints + [len(sentences)]:
            chunk_sentences = sentences[start:end]
            chunk_text = " ".join(chunk_sentences)
            
            # Check if chunk is too large, if so split further
            if len(chunk_text) > self.chunk_size:
                # Split by character size
                sub_chunks = self._split_large_chunk(chunk_text, document_id, chunk_index)
                chunks.extend(sub_chunks)
                chunk_index += len(sub_chunks)
            else:
                chunk = Chunk(
                    text=chunk_text.strip(),
                    chunk_id=generate_chunk_id(document_id, chunk_index),
                    metadata={
                        "document_id": document_id,
                        "chunk_index": chunk_index,
                        "chunk_strategy": "semantic",
                    },
                )
                chunks.append(chunk)
                chunk_index += 1
            
            start = end
        
        return chunks
    
    def _split_large_chunk(self, text: str, document_id: str, start_index: int) -> List[Chunk]:
        """Split a large chunk by character size."""
        chunks = []
        chunk_index = start_index
        
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk_text = text[i:i + self.chunk_size]
            chunk = Chunk(
                text=chunk_text.strip(),
                chunk_id=generate_chunk_id(document_id, chunk_index),
                metadata={
                    "document_id": document_id,
                    "chunk_index": chunk_index,
                    "chunk_strategy": "semantic",
                },
            )
            chunks.append(chunk)
            chunk_index += 1
        
        return chunks
