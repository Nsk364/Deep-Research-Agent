#!/usr/bin/env python3

import sys
from pathlib import Path
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def test_synthesis_fix():
    print("Testing synthesis fix...")
    
    try:
        from src.research_agent import ResearchAgent
        
        agent = ResearchAgent(storage_path="./storage", enable_transformer=False)
        
        # Test the cybersecurity query
        result = agent.research("What are the main cybersecurity threats?")
        
        print(f"Confidence: {result.confidence_score:.2f}")
        print(f"Sources: {len(result.sources)}")
        print(f"Response length: {len(result.response)} characters")
        print("\nResponse:")
        print("-" * 50)
        print(result.response)
        print("-" * 50)
        
        # Test if the response contains actual threat information
        if "Malware" in result.response or "Phishing" in result.response or "Network" in result.response:
            print("\n✅ SUCCESS: Response contains actual cybersecurity threat information!")
        else:
            print("\n❌ ISSUE: Response does not contain expected threat information")
            
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_synthesis_fix()