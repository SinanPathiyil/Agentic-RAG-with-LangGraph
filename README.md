# Document Ingestion and Retrieval System

This project implements an agentic RAG system using LangGraph, FastAPI, and Weaviate.

## Features
- **Agentic QA**: Uses LangGraph to decompose queries, retrieve context, and synthesize answers.
- **Multimodal Ingestion**: Parses text, tables, and images using the `unstructured` library.
- **Local Inference**: Designed to work with Ollama for local LLM and Embedding models.
- **Evaluation**: Integrated with Ragas for performance metrics.
- **Dockerized**: Easy deployment with `docker-compose`.

## Getting Started

### Prerequisites
- Docker and Docker Compose
- [Ollama](https://ollama.ai/) installed on the host machine.

### Running the Application
1. **Pull local models**:
   ```bash
   ollama pull llama3
   ollama pull nomic-embed-text
   ```
2. **Start the containers**:
   ```bash
   docker-compose up --build
   ```
3. **Access the API**:
   - API: `http://localhost:8000`
   - Interactive Docs: `http://localhost:8000/docs`

### Using your existing Ollama models
If you already have specific models downloaded in Ollama, you can easily use them by modifying the `docker-compose.yml` file:
- **LLM_MODEL**: The name of your chat model (e.g., `mistral`, `gemma`).
- **EMBEDDING_MODEL**: The name of your embedding model (e.g., `all-minilm`).

Update the `environment` section in `docker-compose.yml`:
```yaml
    environment:
      - LLM_MODEL=your-model-name
      - EMBEDDING_MODEL=your-embedding-model-name
```

## Endpoints
- `POST /ingest`: Upload a PDF for ingestion.
- `POST /query`: Send a JSON query `{"query": "..."}` to the agent.

## Evaluation
Run the evaluation script to see Ragas metrics:
```bash
docker-compose exec backend python evaluation.py
```

```
Task1
├─ backend
│  ├─ agent.py
│  ├─ Dockerfile
│  ├─ evaluation.py
│  ├─ ingestion.py
│  ├─ main.py
│  ├─ requirements.txt
│  └─ __pycache__
├─ data
├─ docker-compose.yml
├─ documents
├─ notebooks
├─ README.md
└─ tests

```