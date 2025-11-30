"""Test script to verify BM25 parameter configuration."""

import sys
from pathlib import Path

# Add parent directory to path for proper imports
sys.path.insert(0, str(Path(__file__).parent.parent))

# Import from src package
from src.retriever import BM25
from src.tokenizer import tokenize



def test_bm25_default_parameters():
    """Test BM25 with default parameters."""
    documents = [
        {'text': 'Python is a programming language', 'path': 'doc1.md', 'header': 'Intro'},
        {'text': 'Python has dynamic typing', 'path': 'doc2.md', 'header': 'Features'},
    ]
    
    bm25 = BM25(documents)
    assert bm25.k1 == 1.5, f"Expected k1=1.5, got {bm25.k1}"
    assert bm25.b == 0.75, f"Expected b=0.75, got {bm25.b}"
    print("✓ BM25 default parameters test passed")


def test_bm25_custom_parameters():
    """Test BM25 with custom parameters."""
    documents = [
        {'text': 'Python is a programming language', 'path': 'doc1.md', 'header': 'Intro'},
        {'text': 'Python has dynamic typing', 'path': 'doc2.md', 'header': 'Features'},
    ]
    
    bm25 = BM25(documents, k1=2.0, b=0.8)
    assert bm25.k1 == 2.0, f"Expected k1=2.0, got {bm25.k1}"
    assert bm25.b == 0.8, f"Expected b=0.8, got {bm25.b}"
    print("✓ BM25 custom parameters test passed")


def test_bm25_scoring_with_different_params():
    """Test that different parameters produce different scores."""
    documents = [
        {'text': 'Python Python Python programming', 'path': 'doc1.md', 'header': 'Intro'},
        {'text': 'Java programming', 'path': 'doc2.md', 'header': 'Java'},
    ]
    
    query = "Python programming"
    
    # Default parameters
    bm25_default = BM25(documents, k1=1.5, b=0.75)
    score_default = bm25_default.score(query, 0)
    
    # Higher k1 (less saturation, more weight to term frequency)
    bm25_high_k1 = BM25(documents, k1=3.0, b=0.75)
    score_high_k1 = bm25_high_k1.score(query, 0)
    
    # Scores should be different
    assert score_default != score_high_k1, "Different k1 values should produce different scores"
    print(f"✓ BM25 scoring with k1=1.5: {score_default:.4f}")
    print(f"✓ BM25 scoring with k1=3.0: {score_high_k1:.4f}")
    print("✓ Different parameters produce different scores")


if __name__ == "__main__":
    print("Testing BM25 Parameter Configuration...\n")
    
    test_bm25_default_parameters()
    test_bm25_custom_parameters()
    test_bm25_scoring_with_different_params()
    
    print("\n✅ All BM25 parameter tests passed!")
