"""
Test script for vector database and retrieval functionality.

This script demonstrates how to use the vector database and retrieval engine
to perform semantic searches on the processed documents.
"""

import sys
from pathlib import Path
import logging

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.vector_database import FAISSVectorDatabase
from src.retrieval_engine import RetrievalEngine, RetrievalConfig
from src.embedding_generator import EmbeddingGenerator


def setup_logging():
    """Set up logging."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def test_vector_search():
    """Test vector search functionality."""
    logger = logging.getLogger(__name__)
    
    try:
        print("🔍 Testing Vector Search System")
        print("=" * 50)
        
        # Initialize components
        print("1. Initializing components...")
        
        # Vector database
        vector_db = FAISSVectorDatabase(
            storage_path="./storage/vector_index",
            dimension=384
        )
        
        # Load existing index
        print("2. Loading vector index...")
        vector_db.load_index()
        
        stats = vector_db.get_stats()
        print(f"   ✓ Loaded index with {stats['total_vectors']} vectors")
        print(f"   ✓ Dimension: {stats['dimension']}")
        print(f"   ✓ Index type: {stats['index_type']}")
        
        # Embedding generator
        print("3. Loading embedding generator...")
        embedding_generator = EmbeddingGenerator(
            model_name="all-MiniLM-L6-v2",
            cache_dir="./storage/models"
        )
        print(f"   ✓ Model loaded: {embedding_generator.get_model_info()['model_name']}")
        
        # Retrieval engine
        print("4. Initializing retrieval engine...")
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
        print("   ✓ Retrieval engine ready")
        
        # Test queries
        test_queries = [
            "What is artificial intelligence?",
            "How does machine learning work?",
            "Tell me about renewable energy",
            "What are the benefits of solar power?",
            "Space exploration and Mars missions",
            "Future of space technology"
        ]
        
        print("\n5. Testing semantic search...")
        print("-" * 30)
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nQuery {i}: '{query}'")
            
            # Perform search
            results = retrieval_engine.search(query, top_k=3)
            
            if results:
                print(f"   Found {len(results)} results:")
                
                for j, result in enumerate(results, 1):
                    score = result.similarity_score
                    content_preview = result.chunk.content[:100].replace('\n', ' ')
                    doc_name = result.document_metadata.get('filename', 'Unknown')
                    
                    print(f"   {j}. Score: {score:.4f} | Doc: {doc_name}")
                    print(f"      Preview: {content_preview}...")
            else:
                print("   No results found")
        
        # Test multi-query search
        print(f"\n6. Testing multi-query search...")
        multi_queries = [
            "artificial intelligence applications",
            "machine learning algorithms",
            "AI in healthcare and finance"
        ]
        
        multi_results = retrieval_engine.multi_query_search(
            queries=multi_queries,
            top_k=5,
            merge_strategy="union"
        )
        
        print(f"   Multi-query search returned {len(multi_results)} results")
        
        # Test with filters
        print(f"\n7. Testing filtered search...")
        filtered_results = retrieval_engine.search(
            query="energy and environment",
            top_k=5,
            filters={"file_extension": ".md"}  # Only markdown files
        )
        
        print(f"   Filtered search returned {len(filtered_results)} results")
        
        # Print final statistics
        print(f"\n8. System Statistics:")
        retrieval_stats = retrieval_engine.get_retrieval_stats()
        db_stats = retrieval_stats['database_stats']
        
        print(f"   Total vectors: {db_stats['total_vectors']}")
        print(f"   Storage path: {db_stats['storage_path']}")
        print(f"   Chunks indexed: {db_stats['chunks_count']}")
        
        print("\n✅ All tests completed successfully!")
        return True
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main entry point."""
    setup_logging()
    
    print("Deep Researcher Agent - Vector Search Test")
    print("=" * 50)
    
    # Check if index exists
    index_path = Path("./storage/vector_index")
    if not index_path.exists():
        print("❌ Vector index not found!")
        print("Please run 'python build_index.py' first to create the index.")
        return False
    
    # Run tests
    success = test_vector_search()
    
    if success:
        print("\n🎉 Vector search system is working correctly!")
        print("\nNext steps:")
        print("1. The vector database is ready for queries")
        print("2. Build the research agent for multi-step reasoning")
        print("3. Create the CLI interface for user interaction")
    else:
        print("\n❌ Vector search test failed!")
        return False
    
    return True


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)