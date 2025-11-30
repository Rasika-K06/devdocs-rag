"""FastAPI server for the RAG documentation search system."""

from pathlib import Path
from typing import AsyncGenerator

import ollama
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from .retriever import HybridRetriever
from .build_index import build_index


# Initialize FastAPI app
app = FastAPI(title="RAG Documentation Search API")

# Add CORS middleware to allow frontend requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global retriever instance (loaded on startup)
retriever: HybridRetriever = None


class Query(BaseModel):
    """Request model for search queries."""
    text: str


class IndexRequest(BaseModel):
    """Request model for indexing a directory."""
    corpus_path: str


@app.on_event("startup")
async def startup_event():
    """Load the retriever on application startup."""
    global retriever
    print("Loading hybrid retriever...")
    retriever = HybridRetriever("index")
    print("✓ Server ready!")


async def generate_response(query: str) -> AsyncGenerator[str, None]:
    """
    Generate streaming LLM response for a query.
    
    This async generator retrieves relevant context using hybrid search,
    constructs a prompt, and streams the LLM response token by token.
    
    Args:
        query: User's query string
        
    Yields:
        Tokens from the LLM response as they are generated
    """
    # Retrieve relevant context
    context_docs = retriever.retrieve(query, k=5, alpha=0.6)
    
    # Send source documents first as JSON
    import json
    sources = [{'path': doc['path'], 'header': doc['header']} for doc in context_docs]
    yield f"__SOURCES__{json.dumps(sources)}__SOURCES__\n"
    
    # Build context string from retrieved documents
    context = "\n\n".join([
        f"[{doc['path']} - {doc['header']}]\n{doc['text']}"
        for doc in context_docs
    ])
    
    # Construct prompt with system instructions
    system_prompt = """You are a helpful assistant that answers questions based on the provided documentation context.

IMPORTANT RULES:
1. Answer ONLY using information from the provided context below
2. If the context doesn't contain enough information to answer, say "I don't have enough information in the documentation to answer that."
3. Be concise and direct in your answers
4. Cite which document section you're referencing when relevant
5. Do not make up information or use knowledge outside the provided context

CONTEXT:
{context}
"""
    
    # Create the full prompt
    full_prompt = system_prompt.format(context=context)
    
    # Stream response from Ollama
    client = ollama.AsyncClient()
    
    stream = await client.chat(
        model='llama3:8b',
        messages=[
            {'role': 'system', 'content': full_prompt},
            {'role': 'user', 'content': query}
        ],
        stream=True,
    )
    
    # Yield tokens as they arrive
    async for chunk in stream:
        if 'message' in chunk and 'content' in chunk['message']:
            token = chunk['message']['content']
            yield token


@app.post("/ask")
async def ask_question(query: Query):
    """
    Answer a question using RAG with streaming response.
    
    This endpoint retrieves relevant documentation context and streams
    an LLM-generated answer token by token.
    
    Args:
        query: Query object with text field
        
    Returns:
        StreamingResponse with text/event-stream content type
        
    Example:
        POST /ask
        {"text": "How do I install Python?"}
    """
    return StreamingResponse(
        generate_response(query.text),
        media_type='text/event-stream'
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "documents_loaded": len(retriever.vector_db.documents) if retriever else 0
    }


@app.post("/index")
async def index_directory(request: IndexRequest):
    """
    Build a new index from a directory of documents.
    
    This endpoint allows indexing any directory on the server's file system.
    The new index will replace the existing one.
    
    Args:
        request: IndexRequest with corpus_path field
        
    Returns:
        JSON with file_count, chunk_count, and success status
    """
    corpus_path = Path(request.corpus_path)
    
    # Validate directory exists
    if not corpus_path.exists():
        raise HTTPException(status_code=400, detail=f"Directory does not exist: {request.corpus_path}")
    
    if not corpus_path.is_dir():
        raise HTTPException(status_code=400, detail=f"Path is not a directory: {request.corpus_path}")
    
    try:
        # Build index (this might take a while for large directories)
        print(f"\nBuilding index for: {corpus_path}")
        
        # Import here to capture output
        from .chunker import load_corpus, markdown_chunker
        from .vector_db import TinyVectorDB
        
        # Collect chunks
        vector_db = TinyVectorDB()
        all_chunks = []
        file_count = 0
        
        for file_path, content in load_corpus(str(corpus_path)):
            file_count += 1
            chunks = markdown_chunker(file_path, content, chunk_size=250)
            all_chunks.extend(chunks)
        
        if not all_chunks:
            raise HTTPException(status_code=400, detail="No documents found in directory")
        
        # Build and save index
        vector_db.add(all_chunks)
        vector_db.save("index")
        
        # Reload retriever with new index
        global retriever
        retriever = HybridRetriever("index")
        
        print(f"\n✓ Index built successfully!")
        print(f"  Files: {file_count}, Chunks: {len(all_chunks)}")
        
        return {
            "success": True,
            "file_count": file_count,
            "chunk_count": len(all_chunks),
            "corpus_path": str(corpus_path.absolute())
        }
        
    except Exception as e:
        print(f"Error during indexing: {e}")
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
