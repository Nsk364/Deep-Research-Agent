"""
Test script to debug the AI applications query issue.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def test_applications_query():
    """Test the AI applications query to see what's happening."""
    
    print("🔍 Testing AI Applications Query")
    print("=" * 40)
    
    try:
        from src.research_agent import ResearchAgent
        
        # Initialize agent
        agent = ResearchAgent(storage_path="./storage")
        
        # Test the problematic query
        query = "applications of ai"
        print(f"Query: '{query}'")
        
        result = agent.research(query)
        
        print(f"\nResult Analysis:")
        print(f"Confidence: {result.confidence_score:.2f}")
        print(f"Sources: {len(result.sources)}")
        
        if result.sources:
            print(f"\nRetrieved Content Preview:")
            content = result.sources[0].chunk.content
            print(f"Content length: {len(content)} characters")
            
            # Look for the applications section
            if "Key Applications of AI:" in content:
                print("✅ Applications section IS in the retrieved content!")
                
                # Extract just the applications part
                start_idx = content.find("Key Applications of AI:")
                end_idx = content.find("The field of AI has experienced")
                
                if start_idx != -1 and end_idx != -1:
                    applications_section = content[start_idx:end_idx].strip()
                    print(f"\nApplications Section Found:")
                    print("-" * 30)
                    print(applications_section)
                    print("-" * 30)
                else:
                    print("❌ Could not extract applications section boundaries")
            else:
                print("❌ Applications section NOT found in retrieved content")
        
        print(f"\nActual Response Generated:")
        print(f"'{result.response}'")
        
        # Test with more specific query
        print(f"\n" + "="*50)
        print("Testing with more specific query...")
        
        specific_query = "Key Applications of AI"
        result2 = agent.research(specific_query)
        
        print(f"Query: '{specific_query}'")
        print(f"Confidence: {result2.confidence_score:.2f}")
        print(f"Response: '{result2.response}'")
        
        return True
        
    except Exception as e:
        print(f"❌ Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_applications_query()