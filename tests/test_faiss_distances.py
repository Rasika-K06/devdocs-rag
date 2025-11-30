"""Test script to verify FAISS distance scores are being used correctly."""

import sys
from pathlib import Path
import numpy as np

# Add parent directory to path for proper imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vector_db import TinyVectorDB


def test_vector_db_returns_distances():
    """Test that vector_db.search() can return distances."""
    print("Testing TinyVectorDB distance return...")
    
    # Create sample documents
    documents = [
        {'text': 'Python is a programming language', 'path': 'doc1.md', 'header': 'Intro'},
        {'text': 'Python has dynamic typing and duck typing', 'path': 'doc2.md', 'header': 'Features'},
        {'text': 'Java is also a programming language', 'path': 'doc3.md', 'header': 'Java'},
    ]
    
    # Create and populate vector database
    db = TinyVectorDB()
    db.add(documents)
    
    # Test without distances
    results = db.search('Python programming', k=2, return_distances=False)
    assert isinstance(results, list), "Without distances, should return list"
    assert len(results) == 2, f"Expected 2 results, got {len(results)}"
    print(f"✓ Search without distances: {len(results)} results")
    
    # Test with distances
    results_with_dist, distances = db.search('Python programming', k=2, return_distances=True)
    assert isinstance(results_with_dist, list), "Should return list of documents"
    assert isinstance(distances, np.ndarray), "Should return numpy array of distances"
    assert len(results_with_dist) == len(distances), "Results and distances should have same length"
    assert len(distances) == 2, f"Expected 2 distances, got {len(distances)}"
    print(f"✓ Search with distances: {len(results_with_dist)} results, {len(distances)} distances")
    
    # Check that distances are reasonable
    for i, dist in enumerate(distances):
        assert 0 <= dist <= 2, f"Distance {dist} should be between 0 and 2 for normalized vectors"
        similarity = 1.0 - (dist / 2.0)
        print(f"  Document {i+1}: distance={dist:.4f}, similarity={similarity:.4f}")
    
    # Lower distance should mean higher similarity
    assert distances[0] < distances[1], "First result should have lower distance (higher similarity)"
    print(f"✓ Distance ordering correct: {distances[0]:.4f} < {distances[1]:.4f}")
    
    return True


def test_empty_database():
    """Test search on empty database."""
    print("\nTesting empty database...")
    
    db = TinyVectorDB()
    
    # Test without distances
    results = db.search('query', k=5, return_distances=False)
    assert results == [], "Empty DB should return empty list"
    print("✓ Empty DB returns empty list without distances")
    
    # Test with distances
    results, distances = db.search('query', k=5, return_distances=True)
    assert results == [], "Empty DB should return empty list"
    assert len(distances) == 0, "Empty DB should return empty distance array"
    print("✓ Empty DB returns empty list and array with distances")
    
    return True


if __name__ == "__main__":
    print("Testing FAISS Distance Score Implementation...\n")
    
    try:
        test_vector_db_returns_distances()
        test_empty_database()
        print("\n✅ All distance score tests passed!")
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
