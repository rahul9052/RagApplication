"""
AWS Bedrock LLM implementation.
"""

from typing import List, Dict, Any, Optional, Iterator

from llms.base import BaseLLM
from utils.logger import get_logger

logger = get_logger(__name__)


class BedrockLLM(BaseLLM):
    """AWS Bedrock LLM provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.aws_access_key_id = config.get("aws_access_key_id")
        self.aws_secret_access_key = config.get("aws_secret_access_key")
        self.aws_region = config.get("aws_region", "us-east-1")
        self.model_id = config.get("model_id", self.model_name)
        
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
    
    def generate(self, prompt: str, **kwargs) -> str:
        """Generate a response from AWS Bedrock."""
        try:
            import json
            
            # Determine the provider based on model_id
            if "anthropic" in self.model_id.lower():
                return self._generate_anthropic(prompt, **kwargs)
            elif "amazon" in self.model_id.lower():
                return self._generate_amazon(prompt, **kwargs)
            elif "meta" in self.model_id.lower():
                return self._generate_meta(prompt, **kwargs)
            else:
                # Default to Anthropic format
                return self._generate_anthropic(prompt, **kwargs)
        except Exception as e:
            logger.error(f"Bedrock generation error: {e}")
            raise
    
    def _generate_anthropic(self, prompt: str, **kwargs) -> str:
        """Generate using Anthropic model on Bedrock."""
        import json
        
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "anthropic_version": "bedrock-2023-05-31",
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
                "messages": [{"role": "user", "content": prompt}],
            })
        )
        
        result = json.loads(response["body"].read())
        return result["content"][0]["text"]
    
    def _generate_amazon(self, prompt: str, **kwargs) -> str:
        """Generate using Amazon model on Bedrock."""
        import json
        
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "inputText": prompt,
                "textGenerationConfig": {
                    "maxTokenCount": kwargs.get("max_tokens", self.max_tokens),
                    "temperature": kwargs.get("temperature", self.temperature),
                }
            })
        )
        
        result = json.loads(response["body"].read())
        return result["results"][0]["outputText"]
    
    def _generate_meta(self, prompt: str, **kwargs) -> str:
        """Generate using Meta model on Bedrock."""
        import json
        
        response = self.client.invoke_model(
            modelId=self.model_id,
            contentType="application/json",
            accept="application/json",
            body=json.dumps({
                "prompt": prompt,
                "max_gen_len": kwargs.get("max_tokens", self.max_tokens),
                "temperature": kwargs.get("temperature", self.temperature),
            })
        )
        
        result = json.loads(response["body"].read())
        return result["generation"]
    
    def generate_stream(self, prompt: str, **kwargs) -> Iterator[str]:
        """Generate a streaming response from AWS Bedrock."""
        try:
            import json
            
            response = self.client.invoke_model_with_response_stream(
                modelId=self.model_id,
                contentType="application/json",
                accept="application/json",
                body=json.dumps({
                    "anthropic_version": "bedrock-2023-05-31",
                    "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                    "temperature": kwargs.get("temperature", self.temperature),
                    "messages": [{"role": "user", "content": prompt}],
                })
            )
            
            for event in response["body"]:
                chunk = event.get("chunk")
                if chunk:
                    data = json.loads(chunk.get("bytes").decode())
                    if "delta" in data and "text" in data["delta"]:
                        yield data["delta"]["text"]
        except Exception as e:
            logger.error(f"Bedrock streaming error: {e}")
            raise
    
    async def generate_async(self, prompt: str, **kwargs) -> str:
        """Generate a response asynchronously from AWS Bedrock."""
        # Bedrock doesn't have native async support, use sync
        return self.generate(prompt, **kwargs)
    
    def get_token_count(self, text: str) -> int:
        """Get the token count for a given text."""
        # Approximate token count
        return len(text.split())
    
    def validate_config(self) -> bool:
        """Validate the configuration."""
        if not self.aws_access_key_id or not self.aws_secret_access_key:
            logger.warning("AWS credentials not provided")
            return False
        return True
