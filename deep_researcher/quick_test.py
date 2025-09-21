#!/usr/bin/env python3
"""
Quick test to check what's in the vector database.
"""

import json
import numpy as np
from pathlib import Path

def check_vector_db():
    """Check what's actually in the vector database."""
    
    print("🔍 Checking Vector Database Contents")
    print("=" * 50)
    
    # Check if files exist
    storage_path = Path("./storage")
    
    # Check documents
    docs_file = storage_path / "documents_metadata.json"
    if docs_file.exists():
        with open(docs_file, 'r') as f:
            docs = json.load(f)
        print(f"📄 Documents indexed: {len(docs)}")
        for doc in docs:
            filename = doc['metadata']['filename']
            print(f"   - {filename}")
    
    # Check chunks
    chunks_file = storage_path / "chunks_metadata.json"
    if chunks_file.exists():
        with open(chunks_file, 'r') as f:
            chunks = json.load(f)
        print(f"\n📝 Chunks created: {len(chunks)}")
        
        # Group by document
        doc_chunks = {}
        for chunk in chunks:
            filename = chunk['metadata']['filename']
            if filename not in doc_chunks:
                doc_chunks[filename] = []
            doc_chunks[filename].append(chunk)
        
        for filename, file_chunks in doc_chunks.items():
            print(f"   - {filename}: {len(file_chunks)} chunks")
            
            # Show content preview for cybersecurity and mental health
            if 'cybersecurity' in filename.lower() or 'mental' in filename.lower():
                print(f"     Preview: {file_chunks[0]['content'][:200]}...")
    
    # Check embeddings
    embeddings_file = storage_path / "embeddings.npy"
    if embeddings_file.exists():
        embeddings = np.load(embeddings_file)
        print(f"\n🔢 Embeddings shape: {embeddings.shape}")
    
    # Check vector index
    vector_index_path = storage_path / "vector_index"
    if vector_index_path.exists():
        index_files = list(vector_index_path.glob("*"))
        print(f"\n🗂️  Vector index files: {len(index_files)}")
        for file in index_files:
            print(f"   - {file.name}")

if __name__ == "__main__":
    check_vector_db()