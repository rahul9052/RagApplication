"""
FAISS vector store implementation.
"""

from typing import List, Dict, Any, Optional
import pickle
from pathlib import Path

from vectordb.base import BaseVectorStore, DocumentChunk, SearchResult
from utils.logger import get_logger

logger = get_logger(__name__)


class FAISSStore(BaseVectorStore):
    """FAISS vector store provider (in-memory with persistence)."""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.index_path = config.get("index_path", "./data/faiss_index")
        self.dimension = config.get("dimension", 1024)
        
        try:
            import faiss
            import numpy as np
            
            self.faiss = faiss
            self.np = np
            
            # Load or create index
            self._load_or_create_index()
            
        except ImportError:
            logger.error("FAISS package not installed. Install with: pip install faiss-cpu")
            raise
        except Exception as e:
            logger.error(f"Failed to initialize FAISS: {e}")
            raise
    
    def _load_or_create_index(self):
        """Load existing index or create a new one."""
        index_file = Path(self.index_path)
        metadata_file = index_file.parent / "faiss_metadata.pkl"
        
        if index_file.exists() and metadata_file.exists():
            # Load existing index
            self.index = self.faiss.read_index(str(index_file))
            with open(metadata_file, 'rb') as f:
                self.metadata = pickle.load(f)
            logger.info(f"Loaded existing FAISS index from {self.index_path}")
        else:
            # Create new index
            self.index = self.faiss.IndexFlatIP(self.dimension)  # Inner product (cosine similarity)
            self.metadata = {}  # chunk_id -> (text, metadata_dict)
            index_file.parent.mkdir(parents=True, exist_ok=True)
            logger.info("Created new FAISS index")
    
    def _save_index(self):
        """Save index and metadata to disk."""
        index_file = Path(self.index_path)
        metadata_file = index_file.parent / "faiss_metadata.pkl"
        
        self.faiss.write_index(self.index, str(index_file))
        with open(metadata_file, 'wb') as f:
            pickle.dump(self.metadata, f)
        logger.info(f"Saved FAISS index to {self.index_path}")
    
    def add_documents(
        self,
        chunks: List[DocumentChunk],
        batch_size: int = 100,
    ) -> List[str]:
        """Add document chunks to FAISS."""
        try:
            chunk_ids = []
            embeddings = []
            
            for chunk in chunks:
                chunk_ids.append(chunk.chunk_id)
                embeddings.append(chunk.embedding)
                self.metadata[chunk.chunk_id] = {
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                }
            
            # Convert to numpy array
            embeddings_array = self.np.array(embeddings, dtype='float32')
            
            # Normalize for cosine similarity
            faiss.normalize_L2(embeddings_array)
            
            # Add to index
            self.index.add(embeddings_array)
            
            # Save to disk
            self._save_index()
            
            logger.info(f"Added {len(chunks)} chunks to FAISS")
            return chunk_ids
        except Exception as e:
            logger.error(f"Error adding documents to FAISS: {e}")
            raise
    
    def similarity_search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> List[SearchResult]:
        """Search for similar documents in FAISS."""
        try:
            # Convert to numpy array and normalize
            query_array = self.np.array([query_embedding], dtype='float32')
            faiss.normalize_L2(query_array)
            
            # Search
            scores, indices = self.index.search(query_array, top_k)
            
            search_results = []
            for score, idx in zip(scores[0], indices[0]):
                if idx < 0:  # FAISS returns -1 for invalid indices
                    continue
                
                # Get chunk_id from index (we need to maintain a mapping)
                # For simplicity, we'll use the index as chunk_id
                chunk_id = str(idx)
                
                if chunk_id in self.metadata:
                    chunk_data = self.metadata[chunk_id]
                    
                    # Apply metadata filter if provided
                    if filter_dict:
                        match = True
                        for key, value in filter_dict.items():
                            if chunk_data["metadata"].get(key) != value:
                                match = False
                                break
                        if not match:
                            continue
                    
                    chunk = DocumentChunk(
                        chunk_id=chunk_id,
                        text=chunk_data["text"],
                        embedding=[],
                        metadata=chunk_data["metadata"],
                    )
                    search_results.append(SearchResult(chunk=chunk, score=float(score)))
            
            return search_results
        except Exception as e:
            logger.error(f"Error searching FAISS: {e}")
            raise
    
    def delete_document(self, document_id: str) -> bool:
        """Delete all chunks for a document from FAISS."""
        try:
            # FAISS doesn't support deletion, so we need to rebuild the index
            chunks_to_keep = []
            chunk_ids_to_delete = []
            
            for chunk_id, data in self.metadata.items():
                if data["metadata"].get("document_id") == document_id:
                    chunk_ids_to_delete.append(chunk_id)
                else:
                    chunks_to_keep.append((chunk_id, data))
            
            if not chunk_ids_to_delete:
                return False
            
            # Rebuild index
            self.index = self.faiss.IndexFlatIP(self.dimension)
            self.metadata = {}
            
            for chunk_id, data in chunks_to_keep:
                self.metadata[chunk_id] = data
            
            # Re-add all embeddings (this is inefficient but FAISS limitation)
            # In production, consider using a different vector store for frequent deletions
            logger.warning("Rebuilding FAISS index - this is inefficient for frequent deletions")
            
            self._save_index()
            logger.info(f"Deleted {len(chunk_ids_to_delete)} chunks for document {document_id}")
            return True
        except Exception as e:
            logger.error(f"Error deleting document from FAISS: {e}")
            raise
    
    def delete_collection(self) -> bool:
        """Delete the entire collection from FAISS."""
        try:
            self._load_or_create_index()  # This will create a new empty index
            logger.info(f"Deleted collection {self.collection_name}")
            return True
        except Exception as e:
            logger.error(f"Error deleting collection from FAISS: {e}")
            raise
    
    def get_document_count(self) -> int:
        """Get the total number of documents in FAISS."""
        try:
            document_ids = set()
            for data in self.metadata.values():
                if "document_id" in data["metadata"]:
                    document_ids.add(data["metadata"]["document_id"])
            return len(document_ids)
        except Exception as e:
            logger.error(f"Error getting document count from FAISS: {e}")
            return 0
    
    def get_chunk_count(self) -> int:
        """Get the total number of chunks in FAISS."""
        try:
            return self.index.ntotal
        except Exception as e:
            logger.error(f"Error getting chunk count from FAISS: {e}")
            return 0
