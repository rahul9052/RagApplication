"""
HuggingFace embeddings implementation.
"""

from typing import List, Dict, Any

from embeddings.base import BaseEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class HuggingFaceEmbeddings(BaseEmbedding):
    """HuggingFace embeddings provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.device = config.get("device", "cpu")
        
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModel.from_pretrained(self.model_name).to(self.device)
            self.model.eval()
        except ImportError:
            logger.error("Transformers package not installed. Install with: pip install transformers torch")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize HuggingFace model: {e}")
            raise
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            import torch
            
            inputs = self.tokenizer(
                text,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                # Use mean pooling
                embeddings = outputs.last_hidden_state.mean(dim=1)
                return embeddings[0].cpu().tolist()
        except Exception as e:
            logger.error(f"HuggingFace embedding error: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        try:
            import torch
            
            inputs = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512
            ).to(self.device)
            
            with torch.no_grad():
                outputs = self.model(**inputs)
                embeddings = outputs.last_hidden_state.mean(dim=1)
                return embeddings.cpu().tolist()
        except Exception as e:
            logger.error(f"HuggingFace batch embedding error: {e}")
            raise
    
    async def embed_async(self, text: str) -> List[float]:
        """Generate embedding asynchronously."""
        return self.embed(text)
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        return True
