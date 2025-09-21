import sys
from pathlib import Path
import os

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

print("Quick synthesis test...")

try:
    # Test just the synthesis part
    from src.response_synthesizer import ResponseSynthesizer
    from src.data_models import SearchResult, TextChunk
    
    # Create mock search results with cybersecurity content
    mock_chunk = TextChunk(
        id="test_chunk",
        content="""Malware Attacks:
• Viruses - self-replicating programs that attach to other files
• Trojans - disguised malicious software that appears legitimate
• Ransomware - encrypts files and demands payment for decryption

Phishing and Social Engineering:
• Email phishing - fraudulent emails requesting sensitive information
• Spear phishing - targeted attacks on specific individuals""",
        document_id="test_doc",
        chunk_index=0,
        metadata={"filename": "cybersecurity_guide.txt"}
    )
    
    mock_result = SearchResult(
        chunk=mock_chunk,
        similarity_score=0.8,
        document_metadata={"filename": "cybersecurity_guide.txt"}
    )
    
    # Test synthesis
    synthesizer = ResponseSynthesizer()
    result = synthesizer.synthesize_response(
        query="What are cybersecurity threats?",
        sources=[mock_result]
    )
    
    print(f"Response length: {len(result.response)}")
    print(f"Confidence: {result.confidence_score}")
    print("\nResponse:")
    print("-" * 50)
    print(result.response)
    print("-" * 50)
    
    if "Malware" in result.response and "Phishing" in result.response:
        print("\n✅ SUCCESS: Response contains expected threat information!")
    else:
        print("\n❌ ISSUE: Response missing expected content")
        
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()