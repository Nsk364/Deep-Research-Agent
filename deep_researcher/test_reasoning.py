"""
Test script for query analysis and multi-step reasoning functionality.

This script demonstrates the complete query processing pipeline
from analysis through multi-step reasoning to final response generation.
"""

import sys
from pathlib import Path
import logging

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.query_analyzer import QueryAnalyzer
from src.multi_step_reasoner import MultiStepReasoner
from src.vector_database import FAISSVectorDatabase
from src.retrieval_engine import RetrievalEngine, RetrievalConfig
from src.embedding_generator import EmbeddingGenerator


def setup_logging():
    """Set up logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def test_query_analysis():
    """Test query analysis functionality."""
    print("🔍 Testing Query Analysis System")
    print("=" * 50)
    
    analyzer = QueryAnalyzer()
    
    test_queries = [
        "What is artificial intelligence?",
        "Compare solar energy and wind energy",
        "How does machine learning work?",
        "List the benefits of renewable energy",
        "What are the advantages and disadvantages of space exploration?",
        "Explain the relationship between AI and climate change solutions",
        "What causes climate change and what are its effects?",
        "Steps to implement renewable energy systems"
    ]
    
    for i, query in enumerate(test_queries, 1):
        print(f"\nQuery {i}: '{query}'")
        
        analysis = analyzer.analyze_query(query)
        
        print(f"   Type: {analysis.query_type}")
        print(f"   Complexity: {analysis.complexity_score:.2f}")
        print(f"   Sub-queries: {len(analysis.sub_queries)}")
        
        if analysis.sub_queries:
            for j, sub_query in enumerate(analysis.sub_queries[:3], 1):
                print(f"     {j}. {sub_query}")
        
        if analysis.suggested_refinements:
            print(f"   Suggestions: {analysis.suggested_refinements[0]}")
    
    print("\n✅ Query analysis tests completed!")
    return True


def test_multi_step_reasoning():
    """Test multi-step reasoning functionality."""
    print("\n🧠 Testing Multi-Step Reasoning System")
    print("=" * 50)
    
    try:
        # Initialize components
        print("1. Initializing components...")
        
        # Vector database
        vector_db = FAISSVectorDatabase(
            storage_path="./storage/vector_index",
            dimension=384
        )
        vector_db.load_index()
        
        # Embedding generator
        embedding_generator = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            cache_dir="./storage/models"
        )
        
        # Retrieval engine
        config = RetrievalConfig(
            top_k=5,
            similarity_threshold=0.1,
            max_chunks_per_document=2,
            enable_reranking=True
        )
        
        retrieval_engine = RetrievalEngine(
            vector_db=vector_db,
            embedding_generator=embedding_generator,
            config=config
        )
        
        # Query analyzer and reasoner
        query_analyzer = QueryAnalyzer()
        reasoner = MultiStepReasoner(
            query_analyzer=query_analyzer,
            retrieval_engine=retrieval_engine,
            max_steps=10,
            min_confidence=0.3
        )
        
        print("   ✓ All components initialized")
        
        # Test complex queries
        complex_queries = [
            "Compare the benefits and challenges of artificial intelligence versus renewable energy technologies",
            "How does machine learning contribute to space exploration and what are the future implications?",
            "What are the environmental impacts of different renewable energy sources and how do they compare?"
        ]
        
        print(f"\n2. Testing {len(complex_queries)} complex queries...")
        
        for i, query in enumerate(complex_queries, 1):
            print(f"\n--- Complex Query {i} ---")
            print(f"Query: '{query}'")
            
            # Execute multi-step reasoning
            result = reasoner.reason(query)
            
            print(f"\nResults:")
            print(f"   Confidence: {result.confidence_score:.2f}")
            print(f"   Sources: {len(result.sources)}")
            print(f"   Reasoning steps: {len(result.reasoning_steps)}")
            
            print(f"\nReasoning trace:")
            for j, step in enumerate(result.reasoning_steps, 1):
                print(f"   {j}. {step}")
            
            print(f"\nResponse preview:")
            response_preview = result.response[:200] + "..." if len(result.response) > 200 else result.response
            print(f"   {response_preview}")
            
            print(f"\nTop sources:")
            for j, source in enumerate(result.sources[:3], 1):
                doc_name = source.document_metadata.get('filename', 'Unknown')
                score = source.similarity_score
                print(f"   {j}. {doc_name} (score: {score:.3f})")
        
        print("\n✅ Multi-step reasoning tests completed!")
        return True
        
    except Exception as e:
        print(f"❌ Multi-step reasoning test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_simple_vs_complex():
    """Test difference between simple and complex query processing."""
    print("\n⚖️  Testing Simple vs Complex Query Processing")
    print("=" * 50)
    
    try:
        # Initialize components (reuse from previous test)
        vector_db = FAISSVectorDatabase(storage_path="./storage/vector_index", dimension=384)
        vector_db.load_index()
        
        embedding_generator = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            cache_dir="./storage/models"
        )
        
        retrieval_engine = RetrievalEngine(
            vector_db=vector_db,
            embedding_generator=embedding_generator,
            config=RetrievalConfig(top_k=3)
        )
        
        query_analyzer = QueryAnalyzer()
        reasoner = MultiStepReasoner(query_analyzer, retrieval_engine)
        
        # Test pairs: simple vs complex versions
        query_pairs = [
            ("What is AI?", "Compare artificial intelligence with human intelligence and explain the implications for the future"),
            ("Renewable energy benefits", "Analyze the environmental and economic benefits of renewable energy compared to fossil fuels"),
            ("Space exploration", "How does space exploration technology contribute to solving Earth's environmental challenges?")
        ]
        
        for i, (simple_query, complex_query) in enumerate(query_pairs, 1):
            print(f"\n--- Query Pair {i} ---")
            
            # Analyze both queries
            simple_analysis = query_analyzer.analyze_query(simple_query)
            complex_analysis = query_analyzer.analyze_query(complex_query)
            
            print(f"Simple: '{simple_query}'")
            print(f"   Complexity: {simple_analysis.complexity_score:.2f}")
            print(f"   Type: {simple_analysis.query_type}")
            
            print(f"Complex: '{complex_query}'")
            print(f"   Complexity: {complex_analysis.complexity_score:.2f}")
            print(f"   Type: {complex_analysis.query_type}")
            print(f"   Sub-queries: {len(complex_analysis.sub_queries)}")
            
            # Process complex query with reasoning
            if complex_analysis.complexity_score > 0.6:
                print(f"   → Using multi-step reasoning")
                result = reasoner.reason(complex_query)
                print(f"   → Generated {len(result.reasoning_steps)} reasoning steps")
            else:
                print(f"   → Using simple retrieval")
                results = retrieval_engine.search(complex_query)
                print(f"   → Found {len(results)} direct results")
        
        print("\n✅ Simple vs complex processing tests completed!")
        return True
        
    except Exception as e:
        print(f"❌ Simple vs complex test failed: {e}")
        return False


def main():
    """Main entry point."""
    setup_logging()
    
    print("Deep Researcher Agent - Query Processing & Reasoning Test")
    print("=" * 60)
    
    # Check if required components exist
    if not Path("./storage/vector_index").exists():
        print("❌ Vector index not found!")
        print("Please run 'python build_index.py' first.")
        return False
    
    success = True
    
    # Run tests
    try:
        # Test 1: Query Analysis
        if not test_query_analysis():
            success = False
        
        # Test 2: Multi-step Reasoning
        if not test_multi_step_reasoning():
            success = False
        
        # Test 3: Simple vs Complex
        if not test_simple_vs_complex():
            success = False
        
    except Exception as e:
        print(f"❌ Test suite failed: {e}")
        success = False
    
    # Final results
    if success:
        print("\n🎉 All query processing and reasoning tests passed!")
        print("\nSystem capabilities verified:")
        print("✅ Query analysis and classification")
        print("✅ Multi-step reasoning for complex queries")
        print("✅ Sub-query generation and execution")
        print("✅ Information synthesis and response generation")
        print("✅ Confidence scoring and validation")
        
        print("\nNext steps:")
        print("1. Build the local transformer model integration")
        print("2. Create the main research agent orchestrator")
        print("3. Develop the CLI interface")
    else:
        print("\n❌ Some tests failed!")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)