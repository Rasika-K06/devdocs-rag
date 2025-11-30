"""Unit tests for the tokenizer module."""

import sys
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from tokenizer import tokenize


def test_empty_string():
    """Test tokenization of an empty string."""
    result = tokenize("")
    assert result == []


def test_simple_sentence():
    """Test tokenization of a simple sentence."""
    result = tokenize("Hello world")
    assert result == ["hello", "world"]


def test_punctuation():
    """Test tokenization with punctuation marks."""
    result = tokenize("Hello, world!")
    assert result == ["hello", ",", "world", "!"]


def test_numbers():
    """Test tokenization with numbers."""
    result = tokenize("Python 3.9+ is great!")
    assert result == ["python", "3", ".", "9", "+", "is", "great", "!"]


def test_mixed_case():
    """Test that tokenization converts to lowercase."""
    result = tokenize("HELLO World")
    assert result == ["hello", "world"]


def test_multiple_punctuation():
    """Test tokenization with multiple punctuation marks."""
    result = tokenize("What?! No way...")
    assert result == ["what", "?", "!", "no", "way", ".", ".", "."]


def test_special_characters():
    """Test tokenization with special characters."""
    result = tokenize("code@example.com")
    assert result == ["code", "@", "example", ".", "com"]


def test_whitespace_handling():
    """Test tokenization with multiple whitespace."""
    result = tokenize("hello   world")
    assert result == ["hello", "world"]


def test_underscores():
    """Test tokenization with underscores (part of word characters)."""
    result = tokenize("hello_world")
    assert result == ["hello_world"]


def test_hyphens():
    """Test tokenization with hyphens."""
    result = tokenize("well-known")
    assert result == ["well", "-", "known"]
