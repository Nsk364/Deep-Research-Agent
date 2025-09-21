#!/usr/bin/env python3
"""
Test the fixed search functionality.
"""

import sys
from pathlib import Path
import os

# Set environment variables to reduce TensorFlow noise
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def test_search():
    """Test search with the fixed chunking."""
    
    print("🔍 Testing Fixed Search Functionality")
    print("=" * 50)
    
    try:
        from src.research_agent import ResearchAgent
        
        print("🔄 Initializing Research Agent...")
        agent = ResearchAgent(
            storage_path="./storage",
            enable_transformer=False  # Disable to speed up testing
        )
        
        print("✅ Agent initialized successfully!")
        
        # Test queries that were failing before
        test_queries = [
            "What are the main cybersecurity threats?",
            "Explain mental health considerations",
            "What are sustainable agriculture principles?",
            "How does blockchain technology work?",
        ]
        
        for query in test_queries:
            print(f"\n🔍 Query: '{query}'")
            print("-" * 40)
            
            result = agent.research(query)
            
            print(f"📊 Confidence: {result.confidence_score:.2f}")
            print(f"📚 Sources: {len(result.sources)}")
            
            if result.sources:
                print("📖 Top sources:")
                for i, source in enumerate(result.sources[:3]):
                    filename = source.chunk.metadata.get('filename', 'Unknown')
                    score = source.similarity_score
                    print(f"   {i+1}. {filename} (score: {score:.3f})")
            
            print(f"💬 Response preview: {result.response[:200]}...")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_search()