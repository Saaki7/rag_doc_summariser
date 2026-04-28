# RAG Knowledge Base

A Retrieval Augmented Generation (RAG) system that answers questions strictly from your own documents using a local open-source LLM.

## Stack

| Component | Tool |
|-----------|------|
| LLM | [Ollama](https://ollama.com) (Llama 3.2 / Mistral / any local model) |
| Embeddings | `sentence-transformers` — `all-MiniLM-L6-v2` |
| Vector DB | [ChromaDB](https://www.trychroma.com) (persisted locally) |
| RAG framework | [LangChain](https://www.langchain.com) |
| API | FastAPI |

## Architecture

```
Documents (PDF/TXT/MD/DOCX)
        │
        ▼
  Document Loader
        │
        ▼
  Text Splitter (chunks)
        │
        ▼
  Embeddings (sentence-transformers)
        │
        ▼
  ChromaDB (vector store)
        │
     Query
        │
        ▼
  Retriever (top-k similar chunks)
        │
        ▼
  Prompt + Context ──► Ollama LLM ──► Answer
```

## Prerequisites

1. **Python 3.11+**
2. **Ollama** — install from [ollama.com](https://ollama.com) and pull a model:
   ```bash
   ollama pull llama3.2
   ```

## Setup

```bash
# Clone the repo
git clone <your-repo-url>
cd aiml

# Create virtual environment
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Copy and configure environment
cp .env.example .env
# Edit .env if needed (model name, chunk size, etc.)
```

## Usage

### 1. Add your documents

Drop PDF, TXT, MD, or DOCX files into `data/docs/`.

### 2. Ingest documents into the vector store

```bash
python scripts/ingest.py                          # ingest data/docs/
python scripts/ingest.py --path data/docs/my.pdf  # single file
python scripts/ingest.py --reset                  # clear DB and re-ingest
```

### 3a. CLI — interactive chat

```bash
python main.py
```

### 3b. API — start the server

```bash
uvicorn src.api:app --reload --port 8000
```

API endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | Health check |
| `POST` | `/query` | Ask a question |
| `POST` | `/ingest` | Upload a document via API |
| `DELETE` | `/reset` | Clear the vector store |

Example query:
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the refund policy?"}'
```

## Configuration

Edit `.env` to change defaults:

| Variable | Default | Description |
|----------|---------|-------------|
| `OLLAMA_MODEL` | `llama3.2` | Any model pulled in Ollama |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | HuggingFace embedding model |
| `CHUNK_SIZE` | `500` | Token size per chunk |
| `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `RETRIEVER_K` | `4` | Number of chunks to retrieve |

## Project Structure

```
aiml/
├── data/docs/          # Drop your documents here
├── chroma_db/          # Vector store (auto-created, git-ignored)
├── src/
│   ├── config.py       # Centralised settings
│   ├── document_loader.py  # PDF/TXT/MD/DOCX loaders + splitter
│   ├── vector_store.py # ChromaDB + embeddings setup
│   ├── rag_pipeline.py # RAG chain with source attribution
│   └── api.py          # FastAPI endpoints
├── scripts/
│   └── ingest.py       # CLI document ingestion script
├── main.py             # Interactive CLI
├── requirements.txt
├── .env.example
└── .gitignore
```
