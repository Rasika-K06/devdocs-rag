"""Build the document index from markdown corpus."""

import argparse
from pathlib import Path

from .chunker import load_corpus, markdown_chunker
from .vector_db import TinyVectorDB


def build_index(corpus_dir: str = "data/raw", index_dir: str = "index") -> None:
    """
    Build the vector index from a corpus of markdown documents.
    
    This function orchestrates the entire indexing pipeline:
    1. Load all markdown files from the corpus directory
    2. Chunk each document into semantic segments
    3. Generate embeddings and store in a FAISS index
    4. Save the index to disk
    
    Args:
        corpus_dir: Directory containing markdown documentation files
        index_dir: Directory where the index will be saved
        
    Example:
        >>> build_index("data/raw", "index")
        Processing documents...
        Found 10 markdown files
        Created 150 chunks
        Building vector index...
        Vector database saved to index
    """
    print("Processing documents...")
    
    # Initialize vector database
    vector_db = TinyVectorDB()
    
    # Collect all chunks from all documents
    all_chunks = []
    md_count = 0
    pdf_count = 0
    
    # Load and chunk each document file (markdown or PDF)
    for file_path, content in load_corpus(corpus_dir):
        # Track file types
        if file_path.endswith('.pdf'):
            pdf_count += 1
        elif file_path.endswith('.md'):
            md_count += 1
            
        print(f"  Processing: {file_path}")
        
        # Chunk the document
        chunks = markdown_chunker(file_path, content, chunk_size=250)
        all_chunks.extend(chunks)
    
    file_count = md_count + pdf_count
    print(f"\nFound {file_count} document files:")
    if md_count > 0:
        print(f"  - {md_count} markdown (.md) files")
    if pdf_count > 0:
        print(f"  - {pdf_count} PDF files")
    print(f"Created {len(all_chunks)} chunks")
    
    if not all_chunks:
        print("\nWarning: No documents found to index!")
        print(f"Please add markdown (.md) or PDF files to: {corpus_dir}")
        return
    
    # Build vector index
    print("\nBuilding vector index...")
    vector_db.add(all_chunks)
    
    # Save index to disk
    print(f"\nSaving index...")
    vector_db.save(index_dir)
    
    print(f"\n✓ Index built successfully!")
    print(f"  Total documents: {file_count}")
    print(f"  Total chunks: {len(all_chunks)}")
    print(f"  Index location: {Path(index_dir).absolute()}")


if __name__ == "__main__":
    # Parse command-line arguments
    parser = argparse.ArgumentParser(
        description="Build vector search index from markdown documents",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Use default directory (data/raw)
  python build_index.py
  
  # Index a custom directory
  python build_index.py --corpus "C:\\Users\\YourName\\Documents"
  
  # Index custom directory and save to custom index location
  python build_index.py --corpus "D:\\MyDocs" --index "my_index"
        """
    )
    
    parser.add_argument(
        "--corpus",
        "-c",
        default="data/raw",
        help="Directory containing markdown documents to index (default: data/raw)"
    )
    
    parser.add_argument(
        "--index",
        "-i",
        default="index",
        help="Directory where the index will be saved (default: index)"
    )
    
    args = parser.parse_args()
    
    # Validate corpus directory exists
    corpus_path = Path(args.corpus)
    if not corpus_path.exists():
        print(f"Error: Directory '{args.corpus}' does not exist!")
        print(f"Please provide a valid directory path.")
        exit(1)
    
    if not corpus_path.is_dir():
        print(f"Error: '{args.corpus}' is not a directory!")
        exit(1)
    
    print(f"Corpus directory: {corpus_path.absolute()}")
    print(f"Index directory: {Path(args.index).absolute()}")
    print()
    
    # Build index
    build_index(args.corpus, args.index)
