#!/usr/bin/env python3
"""
Debug script to test vector search functionality.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.vector_database import FAISSVectorDatabase
from src.embedding_generator import EmbeddingGenerator
import numpy as np

def debug_vector_search():
    """Debug the vector search functionality."""
    
    print("🔍 Debug Vector Search")
    print("=" * 50)
    
    # Initialize components
    print("1. Loading vector database...")
    vector_db = FAISSVectorDatabase(
        storage_path="./storage/vector_index",
        dimension=384
    )
    
    try:
        vector_db.load_index()
        stats = vector_db.get_stats()
        print(f"   ✅ Vector DB loaded: {stats['total_vectors']} vectors")
        print(f"   📊 Dimension: {stats['dimension']}")
        print(f"   🏗️  Index type: {stats['index_type']}")
    except Exception as e:
        print(f"   ❌ Failed to load vector DB: {e}")
        return
    
    print("\n2. Loading embedding generator...")
    try:
        embedding_gen = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            cache_dir="./storage/models"
        )
        print(f"   ✅ Embedding generator loaded")
    except Exception as e:
        print(f"   ❌ Failed to load embedding generator: {e}")
        return
    
    # Test queries
    test_queries = [
        "cybersecurity threats",
        "mental health",
        "sustainable agriculture",
        "blockchain technology",
        "machine learning"
    ]
    
    print("\n3. Testing queries...")
    for query in test_queries:
        print(f"\n   🔍 Query: '{query}'")
        
        try:
            # Generate query embedding
            query_embedding = embedding_gen.generate_query_embedding(query)
            print(f"      📊 Query embedding shape: {query_embedding.shape}")
            
            # Search vector database
            results = vector_db.search(
                query_vector=query_embedding,
                k=5,
                threshold=0.0  # No threshold for debugging
            )
            
            print(f"      📋 Found {len(results)} results")
            
            for i, result in enumerate(results[:3]):
                print(f"         {i+1}. Score: {result.similarity_score:.4f}")
                print(f"            Source: {result.chunk.metadata.get('filename', 'Unknown')}")
                print(f"            Preview: {result.chunk.content[:100]}...")
                
        except Exception as e:
            print(f"      ❌ Query failed: {e}")
    
    # Check chunk metadata
    print(f"\n4. Checking chunk metadata...")
    print(f"   📊 Total chunks in metadata: {len(vector_db.chunk_metadata)}")
    
    # Show sample chunks
    print("\n5. Sample chunks:")
    for i, (idx, chunk_meta) in enumerate(list(vector_db.chunk_metadata.items())[:5]):
        filename = chunk_meta['metadata'].get('filename', 'Unknown')
        content_preview = chunk_meta['content'][:100]
        print(f"   {i+1}. Index {idx}: {filename}")
        print(f"      Preview: {content_preview}...")

if __name__ == "__main__":
    debug_vector_search()