"""Comprehensive unit tests for the retriever module (BM25 and HybridRetriever)."""

import sys
from pathlib import Path

# Add parent directory to path for proper imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.retriever import BM25
from src.types import Document


def test_bm25_initialization():
    """Test BM25 initialization with documents."""
    documents = [
        {'text': 'Python programming language', 'path': 'doc1.md', 'header': 'Intro'},
        {'text': 'Java programming language', 'path': 'doc2.md', 'header': 'Java'},
    ]
    
    bm25 = BM25(documents, k1=1.5, b=0.75)
    
    assert bm25.k1 == 1.5
    assert bm25.b == 0.75
    assert len(bm25.documents) == 2
    assert len(bm25.doc_tokens) == 2
    assert bm25.avg_doc_length > 0
    print("✓ BM25 initialization test passed")


def test_bm25_scoring():
    """Test BM25 score calculation."""
    documents = [
        {'text': 'Python is a programming language', 'path': 'doc1.md', 'header': 'Python'},
        {'text': 'Java is also a programming language', 'path': 'doc2.md', 'header': 'Java'},
        {'text': 'The weather is nice today', 'path': 'doc3.md', 'header': 'Weather'},
    ]
    
    bm25 = BM25(documents)
    
    # Query for "Python programming"
    score_python = bm25.score("Python programming", 0)
    score_java = bm25.score("Python programming", 1)
    score_weather = bm25.score("Python programming", 2)
    
    # Document 1 (Python) should score highest
    assert score_python > score_java, "Python doc should score higher than Java doc"
    assert score_python > score_weather, "Python doc should score higher than weather doc"
    assert score_java > score_weather, "Java doc should score higher than weather doc (has 'programming')"
    
    print(f"✓ BM25 scoring test passed (scores: {score_python:.4f}, {score_java:.4f}, {score_weather:.4f})")


def test_bm25_search_ranking():
    """Test that BM25 ranks relevant docs higher."""
    documents = [
        {'text': 'Python Python Python programming', 'path': 'doc1.md', 'header': 'Python'},
        {'text': 'Java programming', 'path': 'doc2.md', 'header': 'Java'},
        {'text': 'Cats and dogs are animals', 'path': 'doc3.md', 'header': 'Animals'},
        {'text': 'Python is great for machine learning', 'path': 'doc4.md', 'header': 'ML'},
    ]
    
    bm25 = BM25(documents)
    results = bm25.search("Python programming", k=3)
    
    # Should return top 3 results
    assert len(results) == 3
    
    # First result should be the most relevant (has both "Python" and "programming")
    assert "Python" in results[0]['text']
    
    # Third result should not be about animals
    assert results[2]['header'] != 'Animals'
    
    print(f"✓ BM25 search ranking test passed (top result: {results[0]['header']})")


def test_bm25_idf_calculation():
    """Test IDF score calculation."""
    documents = [
        {'text': 'Python is great', 'path': 'doc1.md', 'header': 'Doc1'},
        {'text': 'Java is great', 'path': 'doc2.md', 'header': 'Doc2'},
        {'text': 'JavaScript is great', 'path': 'doc3.md', 'header': 'Doc3'},
        {'text': 'Rust is powerful', 'path': 'doc4.md', 'header': 'Doc4'},
    ]
    
    bm25 = BM25(documents)
    
    # "great" appears in 3/4 documents
    # "powerful" appears in 1/4 documents
    # "powerful" should have higher IDF
    
    assert 'great' in bm25.idf_scores
    assert 'powerful' in bm25.idf_scores
    assert bm25.idf_scores['powerful'] > bm25.idf_scores['great'], \
        "Rare terms should have higher IDF scores"
    
    print(f"✓ IDF calculation test passed (IDF 'powerful': {bm25.idf_scores['powerful']:.4f}, 'great': {bm25.idf_scores['great']:.4f})")


def test_bm25_custom_parameters():
    """Test that different k1 and b parameters affect scoring."""
    documents = [
        {'text': 'Python Python Python', 'path': 'doc1.md', 'header': 'Repeated'},
        {'text': 'Python', 'path': 'doc2.md', 'header': 'Single'},
    ]
    
    query = "Python"
    
    # Higher k1 = less saturation (more weight to term frequency)
    bm25_high_k1 = BM25(documents, k1=3.0, b=0.75)
    score_high = bm25_high_k1.score(query, 0)
    
    bm25_low_k1 = BM25(documents, k1=0.5, b=0.75)
    score_low = bm25_low_k1.score(query, 0)
    
    # Higher k1 should give more weight to repeated terms
    assert score_high > score_low, "Higher k1 should result in higher score for repeated terms"
    
    print(f"✓ Custom parameters test passed (k1=3.0: {score_high:.4f}, k1=0.5: {score_low:.4f})")


def test_bm25_empty_query():
    """Test BM25 with empty query."""
    documents = [
        {'text': 'Python programming', 'path': 'doc1.md', 'header': 'Python'},
    ]
    
    bm25 = BM25(documents)
    score = bm25.score("", 0)
    
    # Empty query should return 0 score
    assert score == 0.0
    print("✓ Empty query test passed")


def test_bm25_query_with_unknown_terms():
    """Test BM25 with query containing terms not in corpus."""
    documents = [
        {'text': 'Python programming', 'path': 'doc1.md', 'header': 'Python'},
        {'text': 'Java development', 'path': 'doc2.md', 'header': 'Java'},
    ]
    
    bm25 = BM25(documents)
    
    # Query with completely unknown terms
    score = bm25.score("xyzabc nonsenseword", 0)
    
    # Should return 0 since no terms match
    assert score == 0.0
    
    # Query with mix of known and unknown
    score_mixed = bm25.score("Python xyzabc", 0)
    
    # Should still score based on "Python"
    assert score_mixed > 0
    
    print("✓ Unknown terms test passed")


def test_bm25_document_length_normalization():
    """Test that b parameter affects length normalization."""
    # Short document vs long document with same content
    documents = [
        {'text': 'Python', 'path': 'doc1.md', 'header': 'Short'},
        {'text': 'Python ' + ' '.join(['word'] * 100), 'path': 'doc2.md', 'header': 'Long'},
    ]
    
    query = "Python"
    
    # No length normalization (b=0)
    bm25_no_norm = BM25(documents, k1=1.5, b=0.0)
    score_short_no_norm = bm25_no_norm.score(query, 0)
    score_long_no_norm = bm25_no_norm.score(query, 1)
    
    # Full length normalization (b=1)
    bm25_full_norm = BM25(documents, k1=1.5, b=1.0)
    score_short_full_norm = bm25_full_norm.score(query, 0)
    score_long_full_norm = bm25_full_norm.score(query, 1)
    
    # With no normalization, scores should be similar
    # With full normalization, short doc should score higher
    ratio_no_norm = score_short_no_norm / score_long_no_norm if score_long_no_norm > 0 else float('inf')
    ratio_full_norm = score_short_full_norm / score_long_full_norm if score_long_full_norm > 0 else float('inf')
    
    assert ratio_full_norm > ratio_no_norm, "Length normalization should boost shorter documents more"
    
    print(f"✓ Length normalization test passed (ratio b=0: {ratio_no_norm:.2f}, b=1: {ratio_full_norm:.2f})")


if __name__ == "__main__":
    print("Running BM25 Retriever Unit Tests...\n")
    
    try:
        test_bm25_initialization()
        test_bm25_scoring()
        test_bm25_search_ranking()
        test_bm25_idf_calculation()
        test_bm25_custom_parameters()
        test_bm25_empty_query()
        test_bm25_query_with_unknown_terms()
        test_bm25_document_length_normalization()
        
        print("\n✅ All BM25 retriever tests passed!")
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
