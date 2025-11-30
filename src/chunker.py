"""Document loading and chunking utilities for markdown and PDF files."""

import re
from pathlib import Path
from typing import Generator, List

from .types import Document

try:
    from PyPDF2 import PdfReader
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False
    print("Warning: PyPDF2 not installed. PDF support disabled.")


def load_pdf(pdf_path: Path) -> str:
    """
    Extract text content from a PDF file.
    
    Args:
        pdf_path: Path to the PDF file
        
    Returns:
        Extracted text content as a string
    """
    if not PDF_SUPPORT:
        return ""
    
    try:
        reader = PdfReader(pdf_path)
        text_content = []
        
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text.strip():
                # Add page marker
                text_content.append(f"\n--- Page {page_num} ---\n")
                text_content.append(text)
        
        return '\n'.join(text_content)
    except Exception as e:
        print(f"Error extracting text from PDF: {e}")
        return ""


def load_corpus(root_dir: str) -> Generator[tuple[str, str], None, None]:
    """
    Recursively load all markdown and PDF files from a directory tree.
    
    This generator function walks through the directory structure and yields
    tuples of (file_path, content) for each .md or .pdf file found.
    
    Args:
        root_dir: Root directory path to search for document files
        
    Yields:
        Tuples of (file_path_str, file_content_str) for each document file
        
    Example:
        >>> for path, content in load_corpus("data/raw"):
        ...     print(f"Processing {path}")
    """
    root_path = Path(root_dir)
    
    # Recursively find all .md files
    for md_file in root_path.rglob("*.md"):
        try:
            # Read file content with UTF-8 encoding
            content = md_file.read_text(encoding="utf-8")
            yield str(md_file), content
        except Exception as e:
            # Log error but continue processing other files
            print(f"Error reading {md_file}: {e}")
            continue
    
    # Recursively find all .pdf files if PDF support is available
    if PDF_SUPPORT:
        for pdf_file in root_path.rglob("*.pdf"):
            try:
                print(f"  Extracting text from PDF: {pdf_file.name}")
                content = load_pdf(pdf_file)
                if content:
                    yield str(pdf_file), content
                else:
                    print(f"  Warning: No text extracted from {pdf_file.name}")
            except Exception as e:
                print(f"Error reading {pdf_file}: {e}")
                continue


def markdown_chunker(
    file_path: str, 
    content: str, 
    chunk_size: int = 250
) -> List[Document]:
    """
    Split markdown content into semantic chunks based on headers.
    
    This function splits markdown documents by headers (h1-h6) and ensures
    each chunk doesn't exceed the specified size limit. Chunks are created
    at header boundaries for better semantic coherence.
    
    Args:
        file_path: Path to the markdown file (for metadata)
        content: Markdown content string to chunk
        chunk_size: Maximum number of words per chunk (default: 250)
        
    Returns:
        List of dictionaries with keys:
            - 'path': file path string
            - 'header': header text for the chunk
            - 'text': chunk content text
            
    Example:
        >>> content = "# Title\\nIntro\\n## Section\\nContent here"
        >>> chunks = markdown_chunker("doc.md", content, chunk_size=50)
        >>> len(chunks)
        2
    """
    chunks = []
    
    # Regex pattern to match markdown headers (# through ######)
    header_pattern = r'^(#{1,6})\s+(.+)$'
    
    lines = content.split('\n')
    current_header = "Introduction"  # Default header for content before first header
    current_text = []
    current_word_count = 0
    
    for line in lines:
        # Check if line is a markdown header
        header_match = re.match(header_pattern, line, re.MULTILINE)
        
        if header_match:
            # Save previous chunk if it has content
            if current_text:
                chunk_text = '\n'.join(current_text).strip()
                if chunk_text:
                    chunks.append({
                        'path': file_path,
                        'header': current_header,
                        'text': chunk_text
                    })
            
            # Start new chunk with new header
            current_header = header_match.group(2).strip()
            current_text = []
            current_word_count = 0
        else:
            # Add line to current chunk
            line_words = len(line.split())
            
            # If adding this line would exceed chunk size, save current chunk
            if current_text and current_word_count + line_words > chunk_size:
                chunk_text = '\n'.join(current_text).strip()
                if chunk_text:
                    chunks.append({
                        'path': file_path,
                        'header': current_header,
                        'text': chunk_text
                    })
                current_text = [line]
                current_word_count = line_words
            else:
                current_text.append(line)
                current_word_count += line_words
    
    # Add final chunk if it has content
    if current_text:
        chunk_text = '\n'.join(current_text).strip()
        if chunk_text:
            chunks.append({
                'path': file_path,
                'header': current_header,
                'text': chunk_text
            })
    
    return chunks
