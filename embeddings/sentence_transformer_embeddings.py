"""
Sentence Transformers embeddings implementation.
"""

from typing import List, Dict, Any

from embeddings.base import BaseEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class SentenceTransformerEmbeddings(BaseEmbedding):
    """Sentence Transformers embeddings provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.device = config.get("device", "cpu")
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.model_name, device=self.device)
            self.dimension = self.model.get_sentence_embedding_dimension()
        except ImportError:
            logger.error("Sentence Transformers package not installed. Install with: pip install sentence-transformers")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Sentence Transformer: {e}")
            raise
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        except Exception as e:
            logger.error(f"Sentence Transformer embedding error: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        try:
            embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return embeddings.tolist()
        except Exception as e:
            logger.error(f"Sentence Transformer batch embedding error: {e}")
            raise
    
    async def embed_async(self, text: str) -> List[float]:
        """Generate embedding asynchronously."""
        # Sentence Transformers doesn't support async natively, use sync
        return self.embed(text)
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return True
