"""
AWS Bedrock embeddings implementation.
"""

from typing import List, Dict, Any

from embeddings.base import BaseEmbedding
from utils.logger import get_logger

logger = get_logger(__name__)


class BedrockEmbeddings(BaseEmbedding):
    """AWS Bedrock embeddings provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.aws_access_key_id = config.get("aws_access_key_id")
        self.aws_secret_access_key = config.get("aws_secret_access_key")
        self.aws_region = config.get("aws_region", "us-east-1")
        
        try:
            import boto3
            self.client = boto3.client(
                "bedrock-runtime",
                aws_access_key_id=self.aws_access_key_id,
                aws_secret_access_key=self.aws_secret_access_key,
                region_name=self.aws_region,
            )
        except ImportError:
            logger.error("Boto3 package not installed. Install with: pip install boto3")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Bedrock client: {e}")
            raise
    
    def embed(self, text: str) -> List[float]:
        """Generate embedding for a single text."""
        try:
            import json
            
            response = self.client.invoke_model(
                modelId=self.model_name,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({"inputText": text})
            )
            
            result = json.loads(response["body"].read())
            return result.get("embedding", [])
        except Exception as e:
            logger.error(f"Bedrock embedding error: {e}")
            raise
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """Generate embeddings for multiple texts."""
        embeddings = []
        for text in texts:
            embedding = self.embed(text)
            embeddings.append(embedding)
        return embeddings
    
    async def embed_async(self, text: str) -> List[float]:
        """Generate embedding asynchronously."""
        return self.embed(text)
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.aws_access_key_id or not self.aws_secret_access_key:
            logger.warning("AWS credentials not provided")
            return False
        return True
