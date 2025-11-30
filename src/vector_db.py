"""Vector database implementation using FAISS for semantic search."""

import pickle
from pathlib import Path
from typing import List, Tuple, Union

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .types import Document


class TinyVectorDB:
    """
    A lightweight vector database using FAISS IndexFlatL2 for similarity search.
    
    This class manages document embeddings using the SentenceTransformer model
    'all-MiniLM-L6-v2' (384 dimensions) and performs L2 normalized similarity
    search for efficient semantic retrieval.
    
    Attributes:
        model: SentenceTransformer model for generating embeddings
        dimension: Embedding dimension size (384 for all-MiniLM-L6-v2)
        index: FAISS IndexFlatL2 for vector similarity search
        documents: List of document dictionaries stored in the database
    """
    
    def __init__(self, dimension: int = 384):
        """
        Initialize the vector database with a SentenceTransformer model.
        
        Args:
            dimension: Size of embedding vectors (default: 384)
        """
        self.dimension = dimension
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        self.index = faiss.IndexFlatL2(dimension)
        self.documents: List[Document] = []
    
    def add(self, documents: List[Document]) -> None:
        """
        Add documents to the vector database and generate embeddings.
        
        This method encodes document texts, normalizes the embeddings for
        cosine similarity via L2 distance, and adds them to the FAISS index.
        
        Args:
            documents: List of document dicts with at least a 'text' key
            
        Example:
            >>> db = TinyVectorDB()
            >>> docs = [{'text': 'Python is great', 'path': 'intro.md'}]
            >>> db.add(docs)
        """
        if not documents:
            return
        
        # Extract text from documents
        texts = [doc['text'] for doc in documents]
        
        # Generate embeddings using the sentence transformer model
        embeddings = self.model.encode(texts, show_progress_bar=True)
        
        # Normalize embeddings for cosine similarity using L2 distance
        # After normalization, L2 distance approximates cosine distance
        embeddings = embeddings.astype('float32')
        faiss.normalize_L2(embeddings)
        
        # Add embeddings to FAISS index
        self.index.add(embeddings)
        
        # Store documents for retrieval
        self.documents.extend(documents)
    
    def search(self, query: str, k: int = 5, return_distances: bool = False) -> Union[List[Document], Tuple[List[Document], np.ndarray]]:
        """
        Search for the k most similar documents to the query.
        
        This method encodes the query, normalizes it, and performs similarity
        search in the FAISS index to find the nearest neighbors.
        
        Args:
            query: Query text string
            k: Number of top results to return (default: 5)
            return_distances: If True, return (documents, distances) tuple
                            If False, return only documents (default: False)
            
        Returns:
            If return_distances=False: List of k most similar document dictionaries
            If return_distances=True: Tuple of (documents list, distances array)
            
        Example:
            >>> db = TinyVectorDB()
            >>> db.add([{'text': 'Python programming', 'path': 'py.md'}])
            >>> results = db.search('Python code', k=1)
            >>> len(results)
            1
            >>> results, distances = db.search('Python code', k=1, return_distances=True)
            >>> len(results), len(distances)
            (1, 1)
        """
        if self.index.ntotal == 0:
            return ([], np.array([])) if return_distances else []
        
        # Encode and normalize the query
        query_embedding = self.model.encode([query])
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Search for k nearest neighbors
        # Limit k to the number of documents in the index
        k = min(k, self.index.ntotal)
        distances, indices = self.index.search(query_embedding, k)
        
        # Retrieve corresponding documents
        results = []
        for idx in indices[0]:
            if 0 <= idx < len(self.documents):
                results.append(self.documents[idx])
        
        # Return documents with or without distances
        if return_distances:
            return results, distances[0]
        return results
    
    def save(self, path: str) -> None:
        """
        Save the vector database to disk.
        
        This method saves both the FAISS index and the document metadata
        to the specified directory path.
        
        Args:
            path: Directory path where the database should be saved
            
        Example:
            >>> db = TinyVectorDB()
            >>> db.add([{'text': 'Sample doc', 'path': 'doc.md'}])
            >>> db.save('index')
        """
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        index_file = save_path / "faiss.index"
        faiss.write_index(self.index, str(index_file))
        
        # Save documents metadata
        docs_file = save_path / "documents.pkl"
        with open(docs_file, 'wb') as f:
            pickle.dump(self.documents, f)
        
        print(f"Vector database saved to {path}")
    
    def load(self, path: str) -> None:
        """
        Load the vector database from disk.
        
        This method loads both the FAISS index and document metadata
        from the specified directory path.
        
        Args:
            path: Directory path from which to load the database
            
        Example:
            >>> db = TinyVectorDB()
            >>> db.load('index')
            >>> results = db.search('query text')
        """
        load_path = Path(path)
        
        # Load FAISS index
        index_file = load_path / "faiss.index"
        self.index = faiss.read_index(str(index_file))
        
        # Load documents metadata
        docs_file = load_path / "documents.pkl"
        with open(docs_file, 'rb') as f:
            self.documents = pickle.load(f)
        
        print(f"Vector database loaded from {path}")
