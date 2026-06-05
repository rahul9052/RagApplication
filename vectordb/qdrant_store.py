"""
Qdrant vector store implementation.
"""

from typing import List, Dict, Any, Optional

from vectordb.base import BaseVectorStore, DocumentChunk, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class QdrantStore(BaseVectorStore):
    """Qdrant vector store provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.url = config.get("url", "http://localhost:6333")
        self.api_key = config.get("api_key")
        self.dimension = config.get("dimension", 1024)
        
        try:
            from qdrant_client import QdrantClient
            from qdrant_client.models import Distance, VectorParams, PointStruct
            
            self.client = QdrantClient(
                url=self.url,
                api_key=self.api_key,
            )
            
            # Create collection if it doesn't exist
            self._ensure_collection()
            
        except ImportError:
            logger.error("Qdrant client package not installed. Install with: pip install qdrant-client")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize Qdrant: {e}")
            raise
    
    def _ensure_collection(self):
        """Ensure the collection exists."""
        from qdrant_client.models import Distance, VectorParams
        
        try:
            collections = self.client.get_collections().collections
            collection_names = [c.name for c in collections]
            
            if self.collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.dimension,
                        distance=Distance.COSINE,
                    ),
                )
                logger.info(f"Created Qdrant collection: {self.collection_name}")
        except Exception as e:
            logger.error(f"Error ensuring Qdrant collection: {e}")
            raise
    
    def add_documents(
        self,
        chunks: List[DocumentChunk],
        batch_size: int = 100,
    ) -> List[str]:
        """Add document chunks to Qdrant."""
        try:
            from qdrant_client.models import PointStruct
            
            chunk_ids = []
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                
                points = [
                    PointStruct(
                        id=chunk.chunk_id,
                        vector=chunk.embedding,
                        payload={
                            "text": chunk.text,
                            **chunk.metadata,
                        },
                    )
                    for chunk in batch
                ]
                
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                )
                
                chunk_ids.extend([chunk.chunk_id for chunk in batch])
                logger.info(f"Added batch of {len(batch)} chunks to Qdrant")
            
            return chunk_ids
        except Exception as e:
            logger.error(f"Error adding documents to Qdrant: {e}")
            raise
    
    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for similar documents in Qdrant."""
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            search_filter = None
            if filter_dict:
                conditions = [
                    FieldCondition(
                        key=key,
                        match=MatchValue(value=value),
                    )
                    for key, value in filter_dict.items()
                ]
                search_filter = Filter(must=conditions)
            
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=query_embedding,
                limit=top_k,
                query_filter=search_filter,
            )
            
            search_results = []
            for result in results:
                chunk = DocumentChunk(
                    chunk_id=str(result.id),
                    text=result.payload.get("text", ""),
                    embedding=[],  # Not returned by search
                    metadata={k: v for k, v in result.payload.items() if k != "text"},
                )
                search_results.append(SearchResult(chunk=chunk, score=result.score))
            
            return search_results
        except Exception as e:
            logger.error(f"Error searching Qdrant: {e}")
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document from Qdrant."""
        try:
            from qdrant_client.models import Filter, FieldCondition, MatchValue
            
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                ),
            )
            logger.info(f"Deleted chunks for document {document_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting document from Qdrant: {e}")
            raise
    
    def delete_collection(self) -> bool:
        """Delete the entire collection from Qdrant."""
        try:
            self.client.delete_collection(collection_name=self.collection_name)
            logger.info(f"Deleted collection {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error deleting collection from Qdrant: {e}")
            raise
    
    def get_document_count(self) -> int:
        """Get the total number of documents in Qdrant."""
        try:
            # This is an approximation - Qdrant doesn't have a direct way to count unique document_ids
            info = self.client.get_collection(self.collection_name)
            return info.points_count
        except Exception as e:
            logger.error(f"Error getting document count from Qdrant: {e}")
            return 0
    
    def get_chunk_count(self) -> int:
        """Get the total number of chunks in Qdrant."""
        try:
            info = self.client.get_collection(self.collection_name)
            return info.points_count
        except Exception as e:
            logger.error(f"Error getting chunk count from Qdrant: {e}")
            return 0
