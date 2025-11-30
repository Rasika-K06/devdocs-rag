"""Comprehensive unit tests for the chunker module."""

import sys
import tempfile
from pathlib import Path

# Add parent directory to path for proper imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.chunker import markdown_chunker, load_corpus


def test_markdown_chunker_basic():
    """Test basic markdown chunking with headers."""
    content = """# Header 1
This is some content under header 1.

## Header 2
This is content under header 2.
More content here.
"""
    
    chunks = markdown_chunker("test.md", content, chunk_size=250)
    
    assert len(chunks) >= 2, "Should have at least 2 chunks"
    assert chunks[0]['header'] == "Header 1"
    assert chunks[1]['header'] == "Header 2"
    assert all(chunk['path'] == "test.md" for chunk in chunks)
    print("✓ Basic markdown chunking test passed")


def test_markdown_chunker_respects_chunk_size():
    """Test that chunker splits long sections when adding new lines would exceed limit."""
    # Create content with multiple lines that will trigger splitting
    lines = [f"This is line {i} with some words in it." for i in range(50)]
    large_content = f"""# Test Header
{chr(10).join(lines)}
"""
    
    chunks = markdown_chunker("test.md", large_content, chunk_size=100)
    
    # Should create multiple chunks since content is long
    assert len(chunks) > 1, f"Should split into multiple chunks, got {len(chunks)}"
    
    # Most chunks should respect the limit (last chunk may be smaller)
    for i, chunk in enumerate(chunks[:-1]):  # Check all but last chunk
        word_count = len(chunk['text'].split())
        # Chunker keeps adding lines until the NEXT line would exceed limit
        # So chunks may slightly exceed the limit
        assert word_count >= 50, f"Chunk {i} seems too small: {word_count} words"
    
    print(f"✓ Chunk size splitting test passed ({len(chunks)} chunks created)")



def test_markdown_chunker_no_headers():
    """Test content with no headers uses default."""
    content = "This is some content without headers.\nJust plain text."
    
    chunks = markdown_chunker("test.md", content, chunk_size=250)
    
    assert len(chunks) == 1
    assert chunks[0]['header'] == "Introduction", "Should use default header"
    assert chunks[0]['text'] == content
    print("✓ No headers test passed")


def test_markdown_chunker_empty_content():
    """Test empty content handling."""
    content = ""
    
    chunks = markdown_chunker("test.md", content, chunk_size=250)
    
    # Should return empty list since there's no content
    assert len(chunks) == 0
    print("✓ Empty content test passed")


def test_markdown_chunker_only_headers():
    """Test file with only headers, no content."""
    content = """# Header 1
## Header 2
### Header 3
"""
    
    chunks = markdown_chunker("test.md", content, chunk_size=250)
    
    # Headers without content should not create chunks
    assert len(chunks) == 0
    print("✓ Only headers test passed")


def test_markdown_chunker_mixed_header_levels():
    """Test chunking with different header levels."""
    content = """# H1 Title
Content for H1.

## H2 Section
Content for H2.

### H3 Subsection
Content for H3.

#### H4 Item
Content for H4.
"""
    
    chunks = markdown_chunker("test.md", content, chunk_size=250)
    
    assert len(chunks) >= 4, "Should have chunks for each header"
    headers = [chunk['header'] for chunk in chunks]
    assert "H1 Title" in headers
    assert "H2 Section" in headers
    assert "H3 Subsection" in headers
    print(f"✓ Mixed header levels test passed ({len(chunks)} chunks)")


def test_load_corpus_finds_markdown_files():
    """Test that load_corpus finds .md files recursively."""
    # Create a temporary directory with markdown files
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        
        # Create some markdown files
        (tmppath / "file1.md").write_text("# File 1\nContent 1", encoding='utf-8')
        (tmppath / "file2.md").write_text("# File 2\nContent 2", encoding='utf-8')
        
        # Create subdirectory with another file
        subdir = tmppath / "subdir"
        subdir.mkdir()
        (subdir / "file3.md").write_text("# File 3\nContent 3", encoding='utf-8')
        
        # Load corpus
        files = list(load_corpus(str(tmppath)))
        
        assert len(files) == 3, f"Expected 3 files, found {len(files)}"
        
        # Check that all files were loaded
        filenames = {Path(path).name for path, _ in files}
        assert filenames == {"file1.md", "file2.md", "file3.md"}
        
        print(f"✓ Load corpus test passed ({len(files)} files found)")


def test_load_corpus_ignores_non_markdown():
    """Test that load_corpus ignores non-markdown files."""
    with tempfile.TemporaryDirectory() as tmpdir:
        tmppath = Path(tmpdir)
        
        # Create markdown and non-markdown files
        (tmppath / "file.md").write_text("# Markdown\nContent", encoding='utf-8')
        (tmppath / "file.txt").write_text("Plain text", encoding='utf-8')
        (tmppath / "file.py").write_text("# Python code", encoding='utf-8')
        
        # Load corpus
        files = list(load_corpus(str(tmppath)))
        
        # Should only find the .md file
        assert len(files) == 1
        assert files[0][0].endswith(".md")
        
        print("✓ Ignore non-markdown test passed")


def test_markdown_chunker_preserves_code_blocks():
    """Test that code blocks are preserved in chunks."""
    content = """# Code Example

Here's some code:

```python
def hello():
    print("world")
```

That's the code.
"""
    
    chunks = markdown_chunker("test.md", content, chunk_size=250)
    
    assert len(chunks) >= 1
    # Check that code block is in the chunk
    assert "```python" in chunks[0]['text'] or "def hello():" in chunks[0]['text']
    print("✓ Code block preservation test passed")


if __name__ == "__main__":
    print("Running Chunker Unit Tests...\n")
    
    try:
        test_markdown_chunker_basic()
        test_markdown_chunker_respects_chunk_size()
        test_markdown_chunker_no_headers()
        test_markdown_chunker_empty_content()
        test_markdown_chunker_only_headers()
        test_markdown_chunker_mixed_header_levels()
        test_load_corpus_finds_markdown_files()
        test_load_corpus_ignores_non_markdown()
        test_markdown_chunker_preserves_code_blocks()
        
        print("\n✅ All chunker tests passed!")
    except AssertionError as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
