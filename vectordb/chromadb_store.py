"""
ChromaDB vector store implementation.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path

from vectordb.base import BaseVectorStore, DocumentChunk, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class ChromaDBStore(BaseVectorStore):
    """ChromaDB vector store provider."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.persist_dir = config.get("persist_dir", "./data/chromadb")
        
        try:
            import chromadb
            from chromadb.config import Settings as ChromaSettings
            
            # Ensure persist directory exists
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            
            self.client = chromadb.PersistentClient(
                path=self.persist_dir,
                settings=ChromaSettings(
                    anonymized_telemetry=False,
                    allow_reset=True,
                )
            )
            
            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )
            
        except ImportError:
            logger.error("ChromaDB package not installed. Install with: pip install chromadb")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize ChromaDB: {e}")
            raise
    
    def add_documents(
        self,
        chunks: List[DocumentChunk],
        batch_size: int = 100,
    ) -> List[str]:
        """Add document chunks to ChromaDB."""
        try:
            chunk_ids = []
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i:i + batch_size]
                
                ids = [chunk.chunk_id for chunk in batch]
                texts = [chunk.text for chunk in batch]
                embeddings = [chunk.embedding for chunk in batch]
                metadatas = [chunk.metadata for chunk in batch]
                
                self.collection.add(
                    ids=ids,
                    documents=texts,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                
                chunk_ids.extend(ids)
                logger.info(f"Added batch of {len(batch)} chunks to ChromaDB")
            
            return chunk_ids
        except Exception as e:
            logger.error(f"Error adding documents to ChromaDB: {e}")
            raise
    
    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for similar documents in ChromaDB."""
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k,
                where=filter_dict,
            )
            
            search_results = []
            if results["ids"] and results["ids"][0]:
                for i, chunk_id in enumerate(results["ids"][0]):
                    chunk = DocumentChunk(
                        chunk_id=chunk_id,
                        text=results["documents"][0][i],
                        embedding=[],  # Not returned by query
                        metadata=results["metadatas"][0][i] if results["metadatas"] else {},
                    )
                    score = results["distances"][0][i] if results["distances"] else 0.0
                    search_results.append(SearchResult(chunk=chunk, score=score))
            
            return search_results
        except Exception as e:
            logger.error(f"Error searching ChromaDB: {e}")
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document from ChromaDB."""
        try:
            # Get all chunks for the document
            results = self.collection.get(
                where={"document_id": document_id},
            )
            
            if results["ids"]:
                self.collection.delete(ids=results["ids"])
                logger.info(f"Deleted {len(results['ids'])} chunks for document {document_id}")
                return True
            
            return False
        except Exception as e:
            logger.error(f"Error deleting document from ChromaDB: {e}")
            raise
    
    def delete_collection(self) -> bool:
        """Delete the entire collection from ChromaDB."""
        try:
            self.client.delete_collection(name=self.collection_name)
            logger.info(f"Deleted collection {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error deleting collection from ChromaDB: {e}")
            raise
    
    def get_document_count(self) -> int:
        """Get the total number of documents in ChromaDB."""
        try:
            # Get unique document_ids from metadata
            results = self.collection.get()
            if results["metadatas"]:
                document_ids = set()
                for metadata in results["metadatas"]:
                    if "document_id" in metadata:
                        document_ids.add(metadata["document_id"])
                return len(document_ids)
            return 0
        except Exception as e:
            logger.error(f"Error getting document count from ChromaDB: {e}")
            return 0
    
    def get_chunk_count(self) -> int:
        """Get the total number of chunks in ChromaDB."""
        try:
            return self.collection.count()
        except Exception as e:
            logger.error(f"Error getting chunk count from ChromaDB: {e}")
            return 0
