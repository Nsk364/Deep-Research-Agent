"""
Simple test for query analysis functionality.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.query_analyzer import QueryAnalyzer

def main():
    print("Testing Query Analyzer...")
    
    analyzer = QueryAnalyzer()
    
    test_queries = [
        "What is artificial intelligence?",
        "Compare solar and wind energy",
        "How does machine learning work?"
    ]
    
    for query in test_queries:
        print(f"\nQuery: {query}")
        analysis = analyzer.analyze_query(query)
        print(f"Type: {analysis.query_type}")
        print(f"Complexity: {analysis.complexity_score:.2f}")
        print(f"Sub-queries: {len(analysis.sub_queries)}")
    
    print("\n✅ Query analyzer working!")

if __name__ == "__main__":
    main()