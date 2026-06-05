# RAG Backend Architecture

## High-Level Architecture Diagram

```mermaid
graph TB
    subgraph "Client Layer"
        Client[Client Application]
    end
    
    subgraph "API Layer"
        API[FastAPI REST API]
        Security[Security Middleware]
        RateLimit[Rate Limiting]
    end
    
    subgraph "Service Layer"
        RAGPipeline[RAG Pipeline Orchestrator]
        QueryProcessor[Query Processor]
        PromptManager[Prompt Manager]
    end
    
    subgraph "Ingestion Layer"
        DocLoader[Document Loader]
        TextCleaner[Text Cleaner]
        Chunker[Chunker]
        Embeddings[Embedding Model]
    end
    
    subgraph "Retrieval Layer"
        Retriever[Retriever]
        Reranker[Reranker]
        VectorStore[Vector Database]
    end
    
    subgraph "LLM Layer"
        LLM[LLM Provider]
    end
    
    subgraph "Memory Layer"
        Memory[Conversation Memory]
    end
    
    subgraph "Storage Layer"
        FileStorage[File Storage]
        VectorDB[Vector DB]
        LogStorage[Logs]
    end
    
    Client --> API
    API --> Security
    API --> RateLimit
    Security --> RAGPipeline
    RateLimit --> RAGPipeline
    RAGPipeline --> QueryProcessor
    RAGPipeline --> PromptManager
    RAGPipeline --> DocLoader
    RAGPipeline --> Chunker
    RAGPipeline --> Embeddings
    RAGPipeline --> Retriever
    RAGPipeline --> Reranker
    RAGPipeline --> LLM
    RAGPipeline --> Memory
    DocLoader --> TextCleaner
    Chunker --> Embeddings
    Embeddings --> VectorStore
    Retriever --> VectorStore
    Retriever --> Reranker
    VectorStore --> VectorDB
    DocLoader --> FileStorage
    API --> LogStorage
```

## Sequence Diagram: Document Ingestion Flow

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Pipeline
    participant Loader
    participant Cleaner
    participant Chunker
    participant Embeddings
    participant VectorDB
    
    Client->>API: POST /documents/upload
    API->>Pipeline: ingest_document(file_path)
    Pipeline->>Loader: load(file_path)
    Loader-->>Pipeline: text + metadata
    Pipeline->>Cleaner: clean(text)
    Cleaner-->>Pipeline: cleaned_text
    Pipeline->>Chunker: chunk(cleaned_text)
    Chunker-->>Pipeline: chunks
    Pipeline->>Embeddings: embed_batch(chunk_texts)
    Embeddings-->>Pipeline: embeddings
    Pipeline->>VectorDB: add_documents(chunks_with_embeddings)
    VectorDB-->>Pipeline: chunk_ids
    Pipeline-->>API: document_id, chunk_count
    API-->>Client: DocumentUploadResponse
```

## Sequence Diagram: Query Flow

```mermaid
sequenceDiagram
    participant Client
    participant API
    participant Pipeline
    participant QueryProcessor
    participant Embeddings
    participant Retriever
    participant Reranker
    participant VectorDB
    participant LLM
    participant Memory
    
    Client->>API: POST /chat/query
    API->>Pipeline: query(question, session_id)
    Pipeline->>QueryProcessor: process(question)
    QueryProcessor-->>Pipeline: processed_query
    Pipeline->>Memory: get_history(session_id)
    Memory-->>Pipeline: history
    Pipeline->>Embeddings: embed(processed_query)
    Embeddings-->>Pipeline: query_embedding
    Pipeline->>Retriever: retrieve(query_embedding)
    Retriever->>VectorDB: similarity_search()
    VectorDB-->>Retriever: results
    Retriever-->>Pipeline: results
    alt Reranking Enabled
        Pipeline->>Reranker: rerank(query, results)
        Reranker-->>Pipeline: reranked_results
    end
    Pipeline->>Pipeline: build_context(results)
    Pipeline->>Pipeline: build_prompt(context, question, history)
    Pipeline->>LLM: generate(prompt)
    LLM-->>Pipeline: answer
    Pipeline->>Memory: add_message(user_msg)
    Pipeline->>Memory: add_message(assistant_msg)
    Pipeline-->>API: answer + sources
    API-->>Client: QueryResponse
```

## Component Diagram

```mermaid
graph LR
    subgraph "Factories"
        LLMFactory[LLM Factory]
        EmbeddingFactory[Embedding Factory]
        VectorStoreFactory[Vector Store Factory]
        ChunkerFactory[Chunker Factory]
        RetrieverFactory[Retriever Factory]
        RerankerFactory[Reranker Factory]
        MemoryFactory[Memory Factory]
    end
    
    subgraph "LLM Providers"
        OpenAI[OpenAI]
        Anthropic[Anthropic]
        Google[Google]
        Ollama[Ollama]
        Azure[Azure OpenAI]
        Bedrock[AWS Bedrock]
    end
    
    subgraph "Embedding Providers"
        OpenAIEmb[OpenAI]
        HuggingFace[HuggingFace]
        SentenceTrans[Sentence Transformers]
        OllamaEmb[Ollama]
        BedrockEmb[AWS Bedrock]
    end
    
    subgraph "Vector Stores"
        Chroma[ChromaDB]
        Qdrant[Qdrant]
        FAISS[FAISS]
    end
    
    subgraph "Chunkers"
        Recursive[Recursive]
        Token[Token-based]
        Semantic[Semantic]
    end
    
    subgraph "Retrievers"
        Similarity[Similarity]
        MMR[MMR]
        Hybrid[Hybrid]
    end
    
    LLMFactory --> OpenAI
    LLMFactory --> Anthropic
    LLMFactory --> Google
    LLMFactory --> Ollama
    LLMFactory --> Azure
    LLMFactory --> Bedrock
    
    EmbeddingFactory --> OpenAIEmb
    EmbeddingFactory --> HuggingFace
    EmbeddingFactory --> SentenceTrans
    EmbeddingFactory --> OllamaEmb
    EmbeddingFactory --> BedrockEmb
    
    VectorStoreFactory --> Chroma
    VectorStoreFactory --> Qdrant
    VectorStoreFactory --> FAISS
    
    ChunkerFactory --> Recursive
    ChunkerFactory --> Token
    ChunkerFactory --> Semantic
    
    RetrieverFactory --> Similarity
    RetrieverFactory --> MMR
    RetrieverFactory --> Hybrid
```

## Data Flow Diagram

```mermaid
graph TD
    A[Document Upload] --> B[Document Loader]
    B --> C[Text Cleaner]
    C --> D[Chunker]
    D --> E[Embedding Model]
    E --> F[Vector Database]
    
    G[User Query] --> H[Query Processor]
    H --> I[Embedding Model]
    I --> J[Retriever]
    J --> F
    F --> J
    J --> K[Reranker]
    K --> L[Context Builder]
    L --> M[Prompt Builder]
    M --> N[LLM]
    N --> O[Response Generator]
    O --> P[Client]
    
    style F fill:#f9f,stroke:#333,stroke-width:4px
    style N fill:#bbf,stroke:#333,stroke-width:4px
```

## Technology Stack

### Core Framework
- **FastAPI**: High-performance async web framework
- **Pydantic**: Data validation using Python type annotations
- **Uvicorn**: ASGI server

### LLM Providers
- OpenAI (GPT-4, GPT-3.5)
- Anthropic Claude
- Google Gemini
- Ollama (Local LLMs)
- Azure OpenAI
- AWS Bedrock

### Embedding Models
- OpenAI Embeddings
- Sentence Transformers
- HuggingFace Transformers
- Ollama Embeddings
- AWS Bedrock Embeddings

### Vector Databases
- ChromaDB
- Qdrant
- FAISS
- (Extensible: Pinecone, Weaviate, Milvus, OpenSearch)

### Document Processing
- PDF (pypdf)
- DOCX (python-docx)
- TXT (built-in)
- CSV (built-in)
- XLSX (openpyxl)
- PPTX (python-pptx)
- HTML (BeautifulSoup)
- Markdown (built-in)

### Security
- JWT Authentication
- API Key Authentication
- Rate Limiting
- Input Validation

### Monitoring & Logging
- Loguru (Structured Logging)
- Prometheus (Metrics)
- OpenTelemetry (Tracing)

### Deployment
- Docker
- Docker Compose
