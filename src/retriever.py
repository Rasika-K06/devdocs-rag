"""Hybrid retrieval system combining BM25 and vector search."""

import math
from typing import Dict, List

from .tokenizer import tokenize
from .types import Document
from .vector_db import TinyVectorDB



class BM25:
    """
    From-scratch implementation of Okapi BM25 ranking algorithm.
    
    BM25 is a probabilistic ranking function used to estimate the relevance
    of documents to a given search query based on term frequency and
    document length normalization.
    
    Attributes:
        k1: Term frequency saturation parameter (default: 1.5)
        b: Length normalization parameter (default: 0.75)
        documents: List of document dictionaries
        doc_tokens: List of tokenized documents
        doc_lengths: List of document lengths in tokens
        avg_doc_length: Average document length across corpus
        idf_scores: Inverse document frequency scores for each term
    """
    
    def __init__(self, documents: List[Document], k1: float = 1.5, b: float = 0.75):
        """
        Initialize BM25 with a document corpus.
        
        Args:
            documents: List of document dicts with 'text' key
            k1: Term frequency saturation parameter (default: 1.5)
                Higher values = less saturation, more weight to term frequency
            b: Length normalization parameter (default: 0.75)
                0 = no normalization, 1 = full normalization by doc length
        """
        self.k1 = k1
        self.b = b
        self.documents = documents
        
        # Tokenize all documents
        self.doc_tokens = [tokenize(doc['text']) for doc in documents]
        
        # Calculate document lengths
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        
        # Calculate average document length
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0
        
        # Calculate IDF scores for all terms
        self.idf_scores = self._calculate_idf()
    
    def _calculate_idf(self) -> Dict[str, float]:
        """
        Calculate Inverse Document Frequency (IDF) for all terms in corpus.
        
        IDF(term) = log((N - df(term) + 0.5) / (df(term) + 0.5))
        where N is the total number of documents and df is document frequency.
        
        Returns:
            Dictionary mapping terms to their IDF scores
        """
        n = len(self.documents)
        idf_scores = {}
        
        # Count document frequency for each term
        df = {}  # document frequency
        for tokens in self.doc_tokens:
            unique_tokens = set(tokens)
            for token in unique_tokens:
                df[token] = df.get(token, 0) + 1
        
        # Calculate IDF for each term
        for term, doc_freq in df.items():
            idf = math.log((n - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0)
            idf_scores[term] = idf
        
        return idf_scores
    
    def score(self, query: str, doc_idx: int) -> float:
        """
        Calculate BM25 score for a query against a specific document.
        
        Args:
            query: Query string
            doc_idx: Index of the document to score
            
        Returns:
            BM25 score as a float
        """
        query_tokens = tokenize(query)
        doc_tokens = self.doc_tokens[doc_idx]
        doc_length = self.doc_lengths[doc_idx]
        
        # Calculate BM25 score
        score = 0.0
        
        # Count term frequencies in document
        term_freq = {}
        for token in doc_tokens:
            term_freq[token] = term_freq.get(token, 0) + 1
        
        # Sum BM25 scores for each query term
        for token in query_tokens:
            if token not in self.idf_scores:
                continue
            
            idf = self.idf_scores[token]
            tf = term_freq.get(token, 0)
            
            # BM25 formula
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * (doc_length / self.avg_doc_length))
            
            score += idf * (numerator / denominator)
        
        return score
    
    def search(self, query: str, k: int = 10) -> List[Document]:
        """
        Search documents using BM25 ranking.
        
        Args:
            query: Query string
            k: Number of top results to return
            
        Returns:
            List of top k documents sorted by BM25 score
        """
        # Score all documents
        scores = []
        for idx in range(len(self.documents)):
            score = self.score(query, idx)
            scores.append((score, idx))
        
        # Sort by score descending
        scores.sort(reverse=True, key=lambda x: x[0])
        
        # Return top k documents
        results = []
        for score, idx in scores[:k]:
            results.append(self.documents[idx])
        
        return results


class HybridRetriever:
    """
    Hybrid retriever combining vector search and BM25 ranking.
    
    This class fuses results from semantic vector search (using FAISS)
    and lexical BM25 search using weighted score normalization.
    
    Attributes:
        vector_db: TinyVectorDB instance for semantic search
        bm25: BM25 instance for lexical search
    """
    
    def __init__(self, index_dir: str = "index", bm25_k1: float = 1.5, bm25_b: float = 0.75):
        """
        Initialize hybrid retriever by loading pre-built indices.
        
        Args:
            index_dir: Directory containing saved vector database
            bm25_k1: BM25 term frequency saturation parameter (default: 1.5)
            bm25_b: BM25 length normalization parameter (default: 0.75)
        """
        # Load vector database
        self.vector_db = TinyVectorDB()
        self.vector_db.load(index_dir)
        
        # Initialize BM25 with the same documents and custom parameters
        self.bm25 = BM25(self.vector_db.documents, k1=bm25_k1, b=bm25_b)
        
        print(f"Hybrid retriever loaded with {len(self.vector_db.documents)} documents")
    
    def retrieve(self, query: str, k: int = 10, alpha: float = 0.5) -> List[Document]:
        """
        Retrieve documents using hybrid search with score fusion.
        
        This method retrieves candidates from both vector search and BM25,
        normalizes their scores, fuses them with weighted averaging, and
        returns the top k re-ranked results.
        
        Args:
            query: Query string
            k: Number of final results to return (default: 10)
            alpha: Weight for vector search (1-alpha for BM25) (default: 0.5)
            
        Returns:
            List of top k documents after hybrid re-ranking
            
        Example:
            >>> retriever = HybridRetriever("index")
            >>> results = retriever.retrieve("how to install Python", k=5)
            >>> len(results)
            5
        """
        # Retrieve more candidates for better fusion (2*k from each method)
        # Get actual distances from vector search for accurate scoring
        vector_results, vector_distances = self.vector_db.search(query, k=2*k, return_distances=True)
        bm25_results = self.bm25.search(query, k=2*k)
        
        # Create a set of all unique documents
        all_docs = {}
        for doc in vector_results + bm25_results:
            doc_id = f"{doc['path']}_{doc['header']}"
            all_docs[doc_id] = doc
        
        # Calculate scores for each document
        doc_scores = {}
        
        # Vector search scores (convert L2 distance to similarity)
        # Since vectors are L2-normalized, distance ranges from 0 to 2
        # Lower distance = higher similarity
        for doc, distance in zip(vector_results, vector_distances):
            doc_id = f"{doc['path']}_{doc['header']}"
            # Convert distance to similarity: similarity = 1 - (distance / 2)
            # This maps [0, 2] distance to [1, 0] similarity
            vector_score = 1.0 - (distance / 2.0)
            doc_scores[doc_id] = {'vector': vector_score, 'bm25': 0.0}
        
        # BM25 scores (actual scores)
        bm25_score_list = []
        for doc in all_docs.values():
            doc_idx = self.vector_db.documents.index(doc)
            bm25_score = self.bm25.score(query, doc_idx)
            bm25_score_list.append(bm25_score)
        
        # Normalize BM25 scores using min-max scaling
        if bm25_score_list:
            min_bm25 = min(bm25_score_list)
            max_bm25 = max(bm25_score_list)
            bm25_range = max_bm25 - min_bm25
            
            for doc in all_docs.values():
                doc_id = f"{doc['path']}_{doc['header']}"
                doc_idx = self.vector_db.documents.index(doc)
                bm25_score = self.bm25.score(query, doc_idx)
                
                # Normalize to [0, 1]
                if bm25_range > 0:
                    normalized_bm25 = (bm25_score - min_bm25) / bm25_range
                else:
                    normalized_bm25 = 0.0
                
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {'vector': 0.0, 'bm25': normalized_bm25}
                else:
                    doc_scores[doc_id]['bm25'] = normalized_bm25
        
        # Normalize vector scores using min-max scaling
        vector_scores = [scores['vector'] for scores in doc_scores.values()]
        if vector_scores:
            min_vector = min(vector_scores)
            max_vector = max(vector_scores)
            vector_range = max_vector - min_vector
            
            if vector_range > 0:
                for doc_id in doc_scores:
                    doc_scores[doc_id]['vector'] = (doc_scores[doc_id]['vector'] - min_vector) / vector_range
        
        # Fuse scores with weighted average
        final_scores = []
        for doc_id, scores in doc_scores.items():
            fused_score = alpha * scores['vector'] + (1 - alpha) * scores['bm25']
            final_scores.append((fused_score, doc_id))
        
        # Sort by fused score descending
        final_scores.sort(reverse=True, key=lambda x: x[0])
        
        # Return top k documents
        results = []
        for _, doc_id in final_scores[:k]:
            results.append(all_docs[doc_id])
        
        return results
