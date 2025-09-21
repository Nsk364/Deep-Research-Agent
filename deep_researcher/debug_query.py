"""
Debug the AI applications query issue.
"""

import sys
from pathlib import Path
import json

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def debug_query():
    """Debug why the AI applications query isn't working properly."""
    
    print("🔍 Debugging AI Applications Query")
    print("=" * 50)
    
    # First, let's check what's in the chunks
    print("1. Checking stored chunks...")
    
    try:
        with open("storage/chunks_metadata.json", 'r') as f:
            chunks_data = json.load(f)
        
        print(f"   Found {len(chunks_data)} chunks")
        
        # Look for the AI document chunk
        ai_chunk = None
        for chunk in chunks_data:
            if "sample_document_1.txt" in chunk.get('metadata', {}).get('filename', ''):
                ai_chunk = chunk
                break
        
        if ai_chunk:
            print(f"   ✓ Found AI document chunk: {ai_chunk['id']}")
            content = ai_chunk['content']
            
            # Check if applications section is there
            if "Key Applications of AI:" in content:
                print("   ✓ 'Key Applications of AI:' found in chunk!")
                
                # Extract the applications
                start = content.find("Key Applications of AI:")
                end = content.find("The field of AI has experienced")
                
                if start != -1 and end != -1:
                    apps_section = content[start:end].strip()
                    print(f"\n   Applications Section:")
                    print(f"   {'-'*30}")
                    lines = apps_section.split('\n')
                    for line in lines[:8]:  # Show first 8 lines
                        print(f"   {line}")
                    print(f"   {'-'*30}")
                
            else:
                print("   ❌ 'Key Applications of AI:' NOT found in chunk")
                print(f"   Content preview: {content[:200]}...")
        
        else:
            print("   ❌ AI document chunk not found")
    
    except Exception as e:
        print(f"   ❌ Error reading chunks: {e}")
    
    # Now test the embedding similarity
    print(f"\n2. Testing embedding similarity...")
    
    try:
        from src.embedding_generator import EmbeddingGenerator
        import numpy as np
        
        # Initialize embedding generator
        emb_gen = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            cache_dir="./storage/models"
        )
        
        # Test different query variations
        queries = [
            "applications of ai",
            "AI applications", 
            "Key Applications of AI",
            "uses of artificial intelligence",
            "what can AI do"
        ]
        
        # Sample text from the applications section
        target_text = "Key Applications of AI: 1. Natural Language Processing 2. Computer Vision 3. Robotics 4. Expert Systems 5. Autonomous Vehicles"
        
        target_embedding = emb_gen.generate_query_embedding(target_text)
        
        print(f"   Testing query similarities:")
        for query in queries:
            query_embedding = emb_gen.generate_query_embedding(query)
            
            # Calculate cosine similarity
            similarity = np.dot(query_embedding, target_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(target_embedding)
            )
            
            print(f"   '{query}' -> similarity: {similarity:.4f}")
    
    except Exception as e:
        print(f"   ❌ Error testing embeddings: {e}")
    
    print(f"\n3. The issue is likely in response synthesis...")
    print(f"   The system retrieves the right chunk but focuses on the wrong part.")
    print(f"   The response synthesizer should extract the applications list specifically.")

if __name__ == "__main__":
    debug_query()