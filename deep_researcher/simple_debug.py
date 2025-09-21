#!/usr/bin/env python3
"""
Simple debug script to check basic functionality.
"""

print("Starting debug...")

try:
    import sys
    from pathlib import Path
    print("✅ Basic imports OK")
    
    # Add current directory to path
    current_dir = Path(__file__).parent
    sys.path.insert(0, str(current_dir))
    print("✅ Path setup OK")
    
    from src.vector_database import FAISSVectorDatabase
    print("✅ Vector database import OK")
    
    from src.embedding_generator import EmbeddingGenerator
    print("✅ Embedding generator import OK")
    
    # Test vector database loading
    print("Loading vector database...")
    vector_db = FAISSVectorDatabase(
        storage_path="./storage/vector_index",
        dimension=384
    )
    print("✅ Vector database created")
    
    vector_db.load_index()
    print("✅ Vector index loaded")
    
    stats = vector_db.get_stats()
    print(f"📊 Stats: {stats}")
    
    print(f"📊 Chunk metadata count: {len(vector_db.chunk_metadata)}")
    
    # Show first few chunks
    for i, (idx, chunk_meta) in enumerate(list(vector_db.chunk_metadata.items())[:3]):
        filename = chunk_meta['metadata'].get('filename', 'Unknown')
        print(f"   Chunk {idx}: {filename}")
    
except Exception as e:
    print(f"❌ Error: {e}")
    import traceback
    traceback.print_exc()