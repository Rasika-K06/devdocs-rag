"""Comprehensive unit tests for the vector_db module."""

import sys
import tempfile
from pathlib import Path

# Add parent directory to path for proper imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.vector_db import TinyVectorDB
from src.types import Document


def test_vector_db_initialization():
    """Test vector database initialization."""
    db = TinyVectorDB(dimension=384)
    
    assert db.dimension == 384
    assert db.model is not None
    assert db.index is not None
    assert db.documents == []
    assert db.index.ntotal == 0  # No vectors added yet
    
    print("✓ Vector DB initialization test passed")


def test_vector_db_add_and_search():
    """Test adding docs and searching."""
    db = TinyVectorDB()
    
    documents = [
        {'text': 'Python is a programming language', 'path': 'doc1.md', 'header': 'Python'},
        {'text': 'Java is also a programming language', 'path': 'doc2.md', 'header': 'Java'},
        {'text': 'Cats are cute animals', 'path': 'doc3.md', 'header': 'Cats'},
    ]
    
    db.add(documents)
    
    # Check that documents were added
    assert len(db.documents) == 3
    assert db.index.ntotal == 3
    
    # Search for Python-related content
    results = db.search('Python programming', k=2)
    
    assert len(results) == 2
    # First result should be the most relevant (Python doc)
    assert 'Python' in results[0]['text']
    
    print("✓ Add and search test passed")


def test_vector_db_search_with_distances():
    """Test that search can return distances."""
    db = TinyVectorDB()
    
    documents = [
        {'text': 'Python programming language', 'path': 'doc1.md', 'header': 'Python'},
        {'text': 'Java programming language', 'path': 'doc2.md', 'header': 'Java'},
    ]
    
    db.add(documents)
    
    # Search with distances
    results, distances = db.search('Python', k=2, return_distances=True)
    
    assert len(results) == 2
    assert len(distances) == 2
    
    # Distances should be in valid range for normalized vectors
    for dist in distances:
        assert 0 <= dist <= 2, f"Distance {dist} out of range [0, 2]"
    
    # First result should have smaller distance (higher similarity)
    assert distances[0] < distances[1], "First result should be closer"
    
    print(f"✓ Search with distances test passed (distances: {distances[0]:.4f}, {distances[1]:.4f})")


def test_vector_db_save_and_load():
    """Test persistence to disk."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # Create and populate database
        db1 = TinyVectorDB()
        documents = [
            {'text': 'Python programming', 'path': 'doc1.md', 'header': 'Python'},
            {'text': 'Java development', 'path': 'doc2.md', 'header': 'Java'},
        ]
        db1.add(documents)
        
        # Save to temp directory
        save_path = str(Path(tmpdir) / "test_index")
        db1.save(save_path)
        
        # Check that files were created
        assert (Path(save_path) / "faiss.index").exists()
        assert (Path(save_path) / "documents.pkl").exists()
        
        # Load into new database
        db2 = TinyVectorDB()
        db2.load(save_path)
        
        # Check that data was loaded correctly
        assert len(db2.documents) == 2
        assert db2.index.ntotal == 2
        assert db2.documents[0]['text'] == 'Python programming'
        
        # Verify search still works
        results = db2.search('Python', k=1)
        assert len(results) == 1
        assert 'Python' in results[0]['text']
        
        print("✓ Save and load test passed")


def test_vector_db_empty_search():
    """Test search with no documents."""
    db = TinyVectorDB()
    
    # Search on empty database without distances
    results = db.search('query', k=5, return_distances=False)
    assert results == []
    
    # Search on empty database with distances
    results, distances = db.search('query', k=5, return_distances=True)
    assert results == []
    assert len(distances) == 0
    
    print("✓ Empty search test passed")


def test_vector_db_k_exceeds_num_docs():
    """Test when k is larger than number of documents."""
    db = TinyVectorDB()
    
    documents = [
        {'text': 'Python', 'path': 'doc1.md', 'header': 'Python'},
        {'text': 'Java', 'path': 'doc2.md', 'header': 'Java'},
    ]
    db.add(documents)
    
    # Request more documents than available
    results = db.search('programming', k=10)
    
    # Should return all available documents (2)
    assert len(results) == 2
    
    print("✓ k exceeds num docs test passed")


def test_vector_db_semantic_similarity():
    """Test that semantically similar docs are retrieved."""
    db = TinyVectorDB()
    
    documents = [
        {'text': 'machine learning and artificial intelligence', 'path': 'doc1.md', 'header': 'ML'},
        {'text': 'neural networks deep learning', 'path': 'doc2.md', 'header': 'DL'},
        {'text': 'cooking recipes for dinner', 'path': 'doc3.md', 'header': 'Food'},
        {'text': 'AI models and algorithms', 'path': 'doc4.md', 'header': 'AI'},
    ]
    db.add(documents)
    
    # Search for ML-related content
    results = db.search('artificial intelligence algorithms', k=3)
    
    # Top results should be ML/AI related, not cooking
    assert results[0]['header'] in ['ML', 'AI', 'DL']
    assert results[1]['header'] in ['ML', 'AI', 'DL']
    
    print(f"✓ Semantic similarity test passed (top results: {results[0]['header']}, {results[1]['header']})")


def test_vector_db_multiple_adds():
    """Test adding documents in multiple batches."""
    db = TinyVectorDB()
    
    # First batch
    batch1 = [
        {'text': 'Python programming', 'path': 'doc1.md', 'header': 'Python'},
    ]
    db.add(batch1)
    assert len(db.documents) == 1
    
    # Second batch
    batch2 = [
        {'text': 'Java programming', 'path': 'doc2.md', 'header': 'Java'},
        {'text': 'Rust programming', 'path': 'doc3.md', 'header': 'Rust'},
    ]
    db.add(batch2)
    assert len(db.documents) == 3
    assert db.index.ntotal == 3
    
    # Search should work across all batches
    results = db.search('programming', k=3)
    assert len(results) == 3
    
    print("✓ Multiple adds test passed")


def test_vector_db_empty_add():
    """Test adding empty document list."""
    db = TinyVectorDB()
    
    # Add empty list
    db.add([])
    
    assert len(db.documents) == 0
    assert db.index.ntotal == 0
    
    print("✓ Empty add test passed")


if __name__ == "__main__":
    print("Running Vector DB Unit Tests...\n")
    
    try:
        test_vector_db_initialization()
        test_vector_db_add_and_search()
        test_vector_db_search_with_distances()
        test_vector_db_save_and_load()
        test_vector_db_empty_search()
        test_vector_db_k_exceeds_num_docs()
        test_vector_db_semantic_similarity()
        test_vector_db_multiple_adds()
        test_vector_db_empty_add()
        
        print("\n✅ All vector DB tests passed!")
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
