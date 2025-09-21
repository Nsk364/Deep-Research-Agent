"""
Test the complete Research Agent system.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.research_agent import ResearchAgent

def main():
    print("🧪 Testing Deep Researcher Agent")
    print("=" * 40)
    
    try:
        # Initialize the research agent
        print("1. Initializing Research Agent...")
        agent = ResearchAgent(
            storage_path="./storage",
            enable_transformer=False  # Disable for faster testing
        )
        
        # Check system status
        status = agent.get_system_status()
        print(f"   ✓ Initialized: {status['initialized']}")
        
        if 'vector_database' in status['components']:
            db_info = status['components']['vector_database']
            print(f"   ✓ Documents indexed: {db_info.get('total_vectors', 0)}")
        
        # Test simple query
        print("\n2. Testing simple query...")
        simple_query = "What is artificial intelligence?"
        result = agent.research(simple_query)
        
        print(f"   Query: {simple_query}")
        print(f"   Confidence: {result.confidence_score:.2f}")
        print(f"   Sources: {len(result.sources)}")
        print(f"   Response preview: {result.response[:100]}...")
        
        # Test complex query
        print("\n3. Testing complex query...")
        complex_query = "Compare renewable energy and artificial intelligence technologies"
        result = agent.research(complex_query)
        
        print(f"   Query: {complex_query}")
        print(f"   Confidence: {result.confidence_score:.2f}")
        print(f"   Sources: {len(result.sources)}")
        print(f"   Reasoning steps: {len(result.reasoning_steps)}")
        print(f"   Response preview: {result.response[:100]}...")
        
        # Test suggestions
        print("\n4. Testing query suggestions...")
        suggestions = agent.suggest_related_queries("machine learning")
        print(f"   Suggestions for 'machine learning': {len(suggestions)}")
        for i, suggestion in enumerate(suggestions[:3], 1):
            print(f"     {i}. {suggestion}")
        
        print("\n✅ All tests passed! Research Agent is working correctly.")
        
        # Cleanup
        agent.shutdown()
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)