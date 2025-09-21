#!/usr/bin/env python3
"""
Debug the response synthesis to see what content is being processed.
"""

import sys
from pathlib import Path
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def debug_synthesis():
    """Debug what content is being synthesized."""
    
    print("🔍 Debug Response Synthesis")
    print("=" * 50)
    
    try:
        from src.research_agent import ResearchAgent
        
        print("Initializing agent...")
        agent = ResearchAgent(storage_path="./storage", enable_transformer=False)
        
        print("Testing cybersecurity query...")
        
        # Get the retrieval engine directly to see what sources are found
        query = "What are cybersecurity threats?"
        
        # Generate query embedding
        query_embedding = agent.embedding_generator.generate_query_embedding(query)
        
        # Search vector database directly
        raw_results = agent.vector_db.search(
            query_vector=query_embedding,
            k=5,
            threshold=0.0
        )
        
        print(f"Found {len(raw_results)} raw results:")
        
        for i, result in enumerate(raw_results):
            print(f"\n--- Result {i+1} ---")
            print(f"Score: {result.similarity_score:.4f}")
            print(f"Source: {result.chunk.metadata.get('filename', 'Unknown')}")
            print(f"Content length: {len(result.chunk.content)} chars")
            print(f"Content preview: {result.chunk.content[:200]}...")
            
            if i == 0:  # Show full content of first result
                print(f"\nFULL CONTENT OF TOP RESULT:")
                print("-" * 40)
                print(result.chunk.content)
                print("-" * 40)
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_synthesis()