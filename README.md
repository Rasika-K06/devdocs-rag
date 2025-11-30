# RAG Documentation Search

![Full answer with cited sources](screenshots/demo.png)

A Retrieval-Augmented Generation (RAG) system for searching and querying developer documentation using hybrid retrieval and streaming LLM responses.


## Features

- **Hybrid Search**: Combines FAISS vector search with BM25 lexical search
- **Semantic Embeddings**: SentenceTransformer (all-MiniLM-L6-v2, 384 dimensions)
- **Custom BM25**: From-scratch Okapi BM25 implementation with configurable parameters
- **Streaming API**: Real-time token-by-token responses via FastAPI
- **Multi-Format**: Supports Markdown (.md) and PDF documents
- **Type Safe**: TypedDict for document structure with comprehensive type hints
- **Well Tested**: 26+ unit tests covering all core functionality

## Tech Stack

- **Vector DB**: FAISS IndexFlatL2 with L2 normalization
- **Embeddings**: SentenceTransformers (all-MiniLM-L6-v2)
- **Ranking**: BM25 (k1=1.5, b=0.75, configurable)
- **API**: FastAPI with async streaming
- **LLM**: Ollama (llama3:8b)

## Quick Start

### Prerequisites

- Python 3.9+
- [Ollama](https://ollama.ai/) installed

### Installation

```bash
# Install Ollama (macOS/Linux)
curl -fsSL https://ollama.ai/install.sh | sh

# Pull LLM model
ollama pull llama3:8b

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Usage

**1. Start the server**

```bash
cd src
python server.py
```

Server runs on `http://localhost:8000`

**2. Open the web UI**

```bash
# macOS
open index.html

# Linux
xdg-open index.html

# Windows
start index.html
```

**3. Index your documentation**

In the web UI sidebar:
- Enter the full path to your documentation folder (e.g., `C:\Users\YourName\Documents\MyDocs`)
- Click "Build Index"
- Wait for confirmation message

You can index any directory on your system without copying files.

**4. Start asking questions!**

Type your questions in the chat box and get AI-powered answers based on your documentation.

## Running Tests

```bash
pytest tests/ -v
```

## Project Structure

```
rag-docs-search/
├── src/
│   ├── types.py           # TypedDict definitions
│   ├── tokenizer.py       # Text tokenization
│   ├── chunker.py         # Document chunking
│   ├── vector_db.py       # FAISS vector database
│   ├── retriever.py       # BM25 and hybrid retrieval
│   ├── build_index.py     # Index building script
│   └── server.py          # FastAPI server
├── tests/
│   ├── test_tokenizer.py
│   ├── test_chunker.py
│   ├── test_retriever.py
│   └── test_vector_db.py
├── data/raw/              # Place docs here
├── index/                 # Generated index
├── index.html             # Web UI
└── README.md
```

## How It Works

### Indexing Pipeline

1. Load `.md` and `.pdf` files from `data/raw`
2. Split by headers (max 250 words per chunk)
3. Generate 384-dim embeddings via SentenceTransformer
4. Store in FAISS index with L2-normalized vectors
5. Save index and metadata to disk

### Query Pipeline

1. User submits query via web UI
2. **Hybrid Retrieval**:
   - Vector search: Top 2k candidates (actual FAISS similarity scores)
   - BM25 search: Top 2k candidates
   - Score fusion: `α * vector_score + (1-α) * bm25_score` (α=0.6)
3. Top k documents passed as context to LLM
4. Ollama generates streaming response
5. Tokens streamed to UI in real-time

### BM25 Implementation

```python
# IDF: log((N - df + 0.5) / (df + 0.5) + 1)
# Score: Σ IDF(qi) * (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * (|d| / avgdl)))
```

## Demo Screenshots

### Indexing Documents
![Building the index from a local directory](screenshots/indexing.png)

### Source Documents Display
![Retrieved source documents shown in sidebar](screenshots/sources.png)

### Streaming AI Responses
![Real-time streaming responses from the LLM](screenshots/streaming.png)



## Configuration

### Adjust Chunk Size

In `src/chunker.py` or `src/build_index.py`:

```python
chunks = markdown_chunker(file_path, content, chunk_size=500)
```

### Tune BM25 Parameters

```python
from src.retriever import HybridRetriever

# Customize BM25 behavior
retriever = HybridRetriever(
    "index",
    bm25_k1=2.0,  # Higher = more weight to term frequency
    bm25_b=0.8    # Higher = more length normalization
)
```

### Change Retrieval Settings

In `src/server.py`:

```python
# Adjust hybrid retrieval
context_docs = retriever.retrieve(
    query,
    k=10,        # Number of results
    alpha=0.7    # Vector vs BM25 weight (0-1)
)
```

### Use Different LLM

In `src/server.py`:

```python
stream = await client.chat(model='llama3.1:70b', ...)
```

## Troubleshooting

**No documents found**  
→ Add `.md` or `.pdf` files to `data/raw/`

**Connection refused**  
→ Ensure server is running: `python src/server.py`

**Ollama model not found**  
→ Run: `ollama pull llama3:8b`

**CORS errors**  
→ Use local server instead of opening HTML directly:
```bash
python -m http.server 8080
```


