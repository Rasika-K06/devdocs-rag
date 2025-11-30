"""Type definitions for the RAG documentation search system."""

from typing import TypedDict


class Document(TypedDict):
    """
    Document structure used throughout the RAG system.
    
    Attributes:
        path: File path to the source document
        header: Section header or title for the document chunk
        text: The actual text content of the document chunk
    """
    path: str
    header: str
    text: str
