import sys
from pathlib import Path
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

print("Testing search functionality...")

try:
    from src.research_agent import ResearchAgent
    
    print("Initializing agent...")
    agent = ResearchAgent(storage_path="./storage", enable_transformer=False)
    
    print("Testing cybersecurity query...")
    result = agent.research("What are cybersecurity threats?")
    
    print(f"Confidence: {result.confidence_score:.2f}")
    print(f"Sources found: {len(result.sources)}")
    
    if result.sources:
        for i, source in enumerate(result.sources[:3]):
            filename = source.chunk.metadata.get('filename', 'Unknown')
            print(f"  {i+1}. {filename}")
    
    print(f"Response: {result.response[:300]}...")
    
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()