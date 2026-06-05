# Production-Ready RAG Backend

A highly modular, configurable, and production-ready Retrieval Augmented Generation (RAG) backend application built with Python, FastAPI, and multiple AI/ML providers.

## Features

- **Multi-LLM Support**: OpenAI, Anthropic Claude, Google Gemini, Ollama, Azure OpenAI, AWS Bedrock
- **Multi-Embedding Support**: OpenAI, Sentence Transformers, HuggingFace, Ollama, AWS Bedrock
- **Multi-Vector Database Support**: ChromaDB, Qdrant, FAISS (extensible to Pinecone, Weaviate, etc.)
- **Document Processing**: PDF, DOCX, TXT, CSV, XLSX, PPTX, HTML, Markdown
- **Chunking Strategies**: Recursive, Semantic, Token-based
- **Retrieval Strategies**: Similarity Search, MMR, Hybrid Search
- **Reranking**: Cross-encoder reranking support
- **Conversation Memory**: Stateless and stateful modes (In-Memory, Redis, PostgreSQL)
- **Security**: JWT Authentication, API Key Authentication, Rate Limiting
- **Monitoring**: Structured Logging, Prometheus Metrics, OpenTelemetry
- **Docker Support**: One-command deployment with Docker Compose

## Architecture

The application follows a clean, modular architecture with Factory Pattern for provider selection:

```
project/
├── api/              # FastAPI endpoints and schemas
├── config/           # Configuration management
├── ingestion/        # Document loading and processing
├── chunking/         # Text chunking strategies
├── embeddings/       # Embedding model providers
├── vectordb/         # Vector database implementations
├── retrievers/       # Retrieval strategies
├── rerankers/       # Reranking models
├── llms/             # LLM providers
├── prompts/          # Prompt templates
├── memory/           # Conversation memory
├── services/         # Business logic (RAG pipeline)
├── utils/            # Utilities (logging, metrics, helpers)
└── tests/            # Test suite
```

## Quick Start

### Prerequisites

- Python 3.11+
- Docker (optional, for containerized deployment)

### Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd RAG
```

2. Create a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Configure environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

5. Run the application:
```bash
python -m api.main
```

The API will be available at `http://localhost:8000`

### Docker Deployment

1. Build and run with Docker Compose:
```bash
docker compose up
```

2. The API will be available at `http://localhost:8000`

## Configuration

The application is highly configurable through environment variables or YAML configuration.

### Key Configuration Options

```env
# LLM Provider
LLM_PROVIDER=openai
MODEL_NAME=gpt-4o

# Embedding Provider
EMBEDDING_PROVIDER=sentence_transformers
EMBEDDING_MODEL=BAAI/bge-large-en-v1.5

# Vector Database
VECTOR_DB=chromadb

# Chunking
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
CHUNKING_STRATEGY=recursive

# Retrieval
RETRIEVAL_STRATEGY=similarity
TOP_K=5
ENABLE_RERANKING=false

# Memory
MEMORY_TYPE=in_memory
```

See `.env.example` for all available configuration options.

## API Endpoints

### Upload Document
```http
POST /api/v1/documents/upload
Content-Type: multipart/form-data

file: <document_file>
additional_metadata: <json_string>
```

### List Documents
```http
GET /api/v1/documents
```

### Delete Document
```http
DELETE /api/v1/documents/{document_id}
```

### Query
```http
POST /api/v1/chat/query
Content-Type: application/json

{
  "question": "What is the document about?",
  "session_id": "optional-session-id",
  "filter_dict": {"department": "finance"}
}
```

### Health Check
```http
GET /api/v1/health
```

### Clear Session
```http
DELETE /api/v1/sessions/{session_id}
```

## Usage Examples

### Python Client

```python
import requests

# Upload a document
with open("document.pdf", "rb") as f:
    response = requests.post(
        "http://localhost:8000/api/v1/documents/upload",
        files={"file": f}
    )
print(response.json())

# Query the documents
response = requests.post(
    "http://localhost:8000/api/v1/chat/query",
    json={"question": "What are the main points?"}
)
print(response.json())
```

### cURL

```bash
# Upload document
curl -X POST "http://localhost:8000/api/v1/documents/upload" \
  -F "file=@document.pdf"

# Query
curl -X POST "http://localhost:8000/api/v1/chat/query" \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the main points?"}'
```

## Switching Providers

### Switch LLM Provider

Simply change the environment variable:

```env
# From OpenAI to Anthropic
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=your-anthropic-key
```

No code changes required!

### Switch Vector Database

```env
# From ChromaDB to Qdrant
VECTOR_DB=qdrant
QDRANT_URL=http://localhost:6333
```

### Switch Embedding Model

```env
# From Sentence Transformers to OpenAI
EMBEDDING_PROVIDER=openai
```

## Development

### Running Tests

```bash
pytest tests/
```

### Code Structure

- **Factories**: Use Factory Pattern for provider selection
- **Dependency Injection**: Components are injected into the pipeline
- **SOLID Principles**: Single responsibility, open/closed, dependency inversion
- **Clean Architecture**: Separation of concerns between layers

### Adding Custom Providers

1. Create a new class inheriting from the base class
2. Implement required methods
3. Register with the factory:

```python
from llms.base import BaseLLM
from llms.factory import LLMFactory

class CustomLLM(BaseLLM):
    def generate(self, prompt: str, **kwargs) -> str:
        # Implementation
        pass

LLMFactory.register_provider("custom", CustomLLM)
```

## Monitoring

### Logs

Logs are stored in the `logs/` directory:
- `app.log`: All application logs
- `error.log`: Error logs only
- `structured.log`: JSON-structured logs for parsing

### Metrics

Metrics are collected using the built-in metrics collector:
- API latency
- Retrieval latency
- LLM latency
- Token counts
- Error rates

## Security

### Authentication

The application supports two authentication methods:

1. **API Key**: Pass via `X-API-Key` header
2. **JWT**: Pass via `Authorization: Bearer <token>` header

### Rate Limiting

Rate limiting is enabled by default (60 requests per minute per IP).

Configure in `.env`:
```env
ENABLE_RATE_LIMITING=true
RATE_LIMIT_PER_MINUTE=60
```

## Performance Considerations

- **Batch Processing**: Embeddings are processed in batches
- **Async Operations**: FastAPI uses async for I/O operations
- **Caching**: Configuration is cached using lru_cache
- **Connection Pooling**: HTTP clients use connection pooling

## Troubleshooting

### Common Issues

1. **Import Error**: Make sure all dependencies are installed
2. **API Key Error**: Verify your API keys in `.env`
3. **Vector DB Connection**: Ensure vector database is running
4. **Memory Error**: Reduce chunk size or batch size for large documents

### Debug Mode

Enable debug mode for detailed logging:
```env
DEBUG=true
LOG_LEVEL=DEBUG
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

MIT License

## Support

For issues and questions, please open an issue on the repository.

## Roadmap

- [ ] Add more vector database providers (Pinecone, Weaviate, Milvus)
- [ ] Implement Redis and PostgreSQL memory backends
- [ ] Add streaming responses
- [ ] Implement multi-query generation
- [ ] Add evaluation metrics
- [ ] Web UI for document management
- [ ] Kubernetes deployment manifests
