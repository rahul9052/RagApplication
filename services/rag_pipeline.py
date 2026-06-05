"""
RAG Pipeline orchestration.
"""

from typing import List, Dict, Any, Optional
from datetime import datetime

from llms.factory import LLMFactory
from embeddings.factory import EmbeddingFactory
from vectordb.factory import VectorStoreFactory
from chunking.factory import ChunkerFactory
from retrievers.factory import RetrieverFactory
from rerankers.factory import RerankerFactory
from memory.factory import MemoryFactory
from services.query_processor import QueryProcessor
from prompts.manager import PromptManager
from ingestion.pipeline import DocumentIngestionPipeline
from vectordb.base import DocumentChunk, SearchResult
from memory.base import Message
from config.settings import get_settings
from utils.logger import get_logger
from utils.metrics import track_time, metrics
from utils.helpers import generate_id

logger = get_logger(__name__)


class RAGPipeline:
    """Main RAG pipeline orchestrator."""
    
    def __init__(self):
        self.settings = get_settings()
        
        # Initialize components
        self.llm = LLMFactory.create()
        self.embedding_model = EmbeddingFactory.create()
        self.vector_store = VectorStoreFactory.create()
        self.chunker = ChunkerFactory.create()
        self.retriever = RetrieverFactory.create(vector_store=self.vector_store)
        self.query_processor = QueryProcessor()
        self.prompt_manager = PromptManager()
        self.ingestion_pipeline = DocumentIngestionPipeline()
        
        # Optional components
        self.reranker = None
        if self.settings.ENABLE_RERANKING:
            self.reranker = RerankerFactory.create()
        
        self.memory = MemoryFactory.create()
    
    @track_time("rag_ingest_document")
    def ingest_document(
        self,
        file_path: str,
        additional_metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Ingest a document into the RAG system.
        
        Args:
            file_path: Path to the document
            additional_metadata: Additional metadata to attach
            
        Returns:
            Dictionary with ingestion results
        """
        logger.info(f"Starting document ingestion: {file_path}")
        
        # Ingest document
        doc_data = self.ingestion_pipeline.ingest(file_path, additional_metadata)
        document_id = doc_data["document_id"]
        text = doc_data["text"]
        metadata = doc_data["metadata"]
        
        # Chunk the document
        chunks = self.chunker.chunk(text, document_id)
        logger.info(f"Created {len(chunks)} chunks")
        
        # Generate embeddings for chunks
        chunk_texts = [chunk.text for chunk in chunks]
        embeddings = self.embedding_model.embed_batch(chunk_texts)
        
        # Create document chunks with embeddings
        doc_chunks = []
        for chunk, embedding in zip(chunks, embeddings):
            chunk_metadata = {
                **metadata,
                **chunk.metadata,
            }
            doc_chunk = DocumentChunk(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                embedding=embedding,
                metadata=chunk_metadata,
            )
            doc_chunks.append(doc_chunk)
        
        # Add to vector store
        chunk_ids = self.vector_store.add_documents(doc_chunks)
        
        metrics.increment("documents_ingested")
        metrics.increment("chunks_created", value=len(chunks))
        
        logger.info(f"Successfully ingested document {document_id} with {len(chunks)} chunks")
        
        return {
            "document_id": document_id,
            "chunk_count": len(chunks),
            "chunk_ids": chunk_ids,
            "metadata": metadata,
        }
    
    @track_time("rag_query")
    def query(
        self,
        question: str,
        session_id: Optional[str] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Query the RAG system.
        
        Args:
            question: User question
            session_id: Optional session ID for conversation memory
            filter_dict: Optional metadata filters
            
        Returns:
            Dictionary with answer and sources
        """
        logger.info(f"Processing query: {question}")
        
        # Process query
        processed_query = self.query_processor.process(question)
        
        # Get conversation history if session_id provided
        history = []
        if session_id:
            history = self.memory.get_history(session_id)
        
        # Generate query embedding
        query_embedding = self.embedding_model.embed(processed_query)
        
        # Retrieve relevant chunks
        results = self.retriever.retrieve(
            query_embedding=query_embedding,
            filter_dict=filter_dict,
        )
        
        # Rerank if enabled
        if self.reranker:
            results = self.reranker.rerank(processed_query, results)
        
        # Build context from results
        context = self._build_context(results)
        
        # Build prompt
        prompt = self.prompt_manager.get_prompt(
            "rag_prompt",
            context=context,
            question=question,
        )
        
        # Add conversation history to prompt if available
        if history:
            prompt = self._add_history_to_prompt(prompt, history)
        
        # Generate answer
        answer = self.llm.generate(prompt)
        
        # Store in memory if session_id provided
        if session_id:
            user_message = Message(
                role="user",
                content=question,
                timestamp=datetime.utcnow().isoformat(),
                metadata={"session_id": session_id},
            )
            assistant_message = Message(
                role="assistant",
                content=answer,
                timestamp=datetime.utcnow().isoformat(),
                metadata={"session_id": session_id},
            )
            self.memory.add_message(user_message)
            self.memory.add_message(assistant_message)
        
        # Build sources
        sources = self._build_sources(results)
        
        metrics.increment("queries_processed")
        
        logger.info(f"Generated answer with {len(sources)} sources")
        
        return {
            "answer": answer,
            "sources": sources,
            "context_used": len(results),
        }
    
    def _build_context(self, results: List[SearchResult]) -> str:
        """Build context string from search results."""
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"[Document {i}] {result.chunk.text}\n"
                f"Source: {result.chunk.metadata.get('file_name', 'Unknown')}"
            )
        return "\n\n".join(context_parts)
    
    def _build_sources(self, results: List[SearchResult]) -> List[Dict[str, Any]]:
        """Build sources list from search results."""
        sources = []
        for result in results:
            sources.append({
                "document": result.chunk.metadata.get("file_name", "Unknown"),
                "chunk_id": result.chunk.chunk_id,
                "score": result.score,
                "metadata": result.chunk.metadata,
            })
        return sources
    
    def _add_history_to_prompt(self, prompt: str, history: List[Dict[str, Any]]) -> str:
        """Add conversation history to prompt."""
        if not history:
            return prompt
        
        history_text = "\n\nConversation History:\n"
        for msg in history[-5:]:  # Last 5 messages
            history_text += f"{msg['role']}: {msg['content']}\n"
        
        return history_text + "\n\n" + prompt
    
    def delete_document(self, document_id: str) -> bool:
        """Delete a document from the RAG system."""
        logger.info(f"Deleting document: {document_id}")
        
        success = self.vector_store.delete_document(document_id)
        
        if success:
            metrics.increment("documents_deleted")
        
        return success
    
    def list_documents(self) -> List[Dict[str, Any]]:
        """List all documents in the system."""
        # This would require a separate document metadata store
        # For now, return basic info from vector store
        doc_count = self.vector_store.get_document_count()
        chunk_count = self.vector_store.get_chunk_count()
        
        return [
            {
                "document_count": doc_count,
                "chunk_count": chunk_count,
            }
        ]
    
    def clear_session(self, session_id: str) -> None:
        """Clear conversation history for a session."""
        self.memory.clear_session(session_id)
        logger.info(f"Cleared session: {session_id}")
