"""Text tokenization utilities for the RAG system."""

import re
from typing import List


def tokenize(text: str) -> List[str]:
    """
    Tokenize text into lowercase alphanumeric tokens and punctuation.
    
    This function converts text to lowercase and splits it into individual
    alphanumeric words and punctuation marks using regex patterns.
    
    Args:
        text: Input text string to tokenize
        
    Returns:
        List of token strings (words and punctuation marks)
        
    Examples:
        >>> tokenize("Hello, world!")
        ['hello', ',', 'world', '!']
        >>> tokenize("Python 3.9+ is great!")
        ['python', '3', '.', '9', '+', 'is', 'great', '!']
    """
    # Convert to lowercase
    text = text.lower()
    
    # Pattern matches alphanumeric sequences OR single punctuation/special chars
    pattern = r'\w+|[^\w\s]'
    
    # Find all matches and return as list
    tokens = re.findall(pattern, text)
    
    return tokens
