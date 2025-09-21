"""
Build FAISS vector index from processed embeddings.

This script creates a FAISS index from the embeddings generated
during the ingestion process, enabling fast similarity search.
"""

import argparse
import logging
import sys
import json
from pathlib import Path
import numpy as np

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.vector_database import FAISSVectorDatabase
from src.data_models import TextChunk


def setup_logging(log_level: str = "INFO"):
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('build_index.log')
        ]
    )


class IndexBuilder:
    """Builds FAISS index from processed data."""
    
    def __init__(self, 
                 storage_path: str,
                 index_type: str = "IndexFlatIP",
                 dimension: int = 384):
        """
        Initialize index builder.
        
        Args:
            storage_path: Path containing processed data
            index_type: FAISS index type
            dimension: Vector dimension
        """
        self.storage_path = Path(storage_path)
        self.index_type = index_type
        self.dimension = dimension
        self.logger = logging.getLogger(__name__)
        
        # Initialize vector database
        self.vector_db = FAISSVectorDatabase(
            storage_path=str(self.storage_path / "vector_index"),
            dimension=dimension,
            index_type=index_type
        )
    
    def build_index(self) -> bool:
        """
        Build FAISS index from processed data.
        
        Returns:
            True if successful, False otherwise
        """
        try:
            self.logger.info("Starting FAISS index building...")
            
            # Load processed data
            chunks = self._load_processed_chunks()
            
            if not chunks:
                self.logger.error("No chunks found to index")
                return False
            
            # Add chunks to vector database
            self.logger.info(f"Adding {len(chunks)} chunks to vector index...")
            self.vector_db.add_vectors(chunks)
            
            # Save the index
            self.logger.info("Saving vector index...")
            self.vector_db.save_index()
            
            # Print statistics
            stats = self.vector_db.get_stats()
            self.logger.info("Index building completed successfully!")
            self.logger.info(f"Total vectors: {stats['total_vectors']}")
            self.logger.info(f"Dimension: {stats['dimension']}")
            self.logger.info(f"Index type: {stats['index_type']}")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Index building failed: {e}")
            return False
    
    def _load_processed_chunks(self) -> list:
        """Load processed chunks from storage."""
        chunks = []
        
        # Load chunk metadata
        chunks_file = self.storage_path / "chunks_metadata.json"
        if not chunks_file.exists():
            self.logger.error(f"Chunks metadata file not found: {chunks_file}")
            return []
        
        with open(chunks_file, 'r', encoding='utf-8') as f:
            chunks_data = json.load(f)
        
        # Load embeddings
        embeddings_file = self.storage_path / "embeddings.npy"
        if not embeddings_file.exists():
            self.logger.error(f"Embeddings file not found: {embeddings_file}")
            return []
        
        embeddings = np.load(embeddings_file)
        
        if len(chunks_data) != len(embeddings):
            self.logger.error(f"Mismatch between chunks ({len(chunks_data)}) and embeddings ({len(embeddings)})")
            return []
        
        # Create TextChunk objects
        for i, chunk_data in enumerate(chunks_data):
            # Convert datetime strings back to proper format if needed
            metadata = chunk_data['metadata'].copy()
            
            chunk = TextChunk(
                id=chunk_data['id'],
                content=chunk_data['content'],
                document_id=chunk_data['document_id'],
                chunk_index=chunk_data['chunk_index'],
                embedding=embeddings[i],
                metadata=metadata
            )
            
            chunks.append(chunk)
        
        self.logger.info(f"Loaded {len(chunks)} chunks with embeddings")
        return chunks
    
    def test_index(self, test_query: str = "artificial intelligence") -> bool:
        """
        Test the built index with a sample query.
        
        Args:
            test_query: Query to test with
            
        Returns:
            True if test successful, False otherwise
        """
        try:
            self.logger.info(f"Testing index with query: '{test_query}'")
            
            # Load the index
            self.vector_db.load_index()
            
            # For testing, we'll create a simple query vector
            # In practice, this would come from the embedding generator
            query_vector = np.random.random(self.dimension).astype('float32')
            
            # Perform search
            results = self.vector_db.search(query_vector, k=5)
            
            self.logger.info(f"Test search returned {len(results)} results")
            
            for i, result in enumerate(results):
                self.logger.info(f"Result {i+1}: Score={result.similarity_score:.4f}, "
                               f"Content preview: {result.chunk.content[:100]}...")
            
            return True
            
        except Exception as e:
            self.logger.error(f"Index test failed: {e}")
            return False


def main():
    """Main entry point for index building."""
    parser = argparse.ArgumentParser(description="Build FAISS Vector Index")
    
    parser.add_argument(
        "--storage_path",
        type=str,
        default="./storage",
        help="Path to processed data storage"
    )
    
    parser.add_argument(
        "--index_type",
        type=str,
        default="IndexFlatIP",
        choices=["IndexFlatIP", "IndexFlatL2", "IndexIVFFlat"],
        help="FAISS index type"
    )
    
    parser.add_argument(
        "--dimension",
        type=int,
        default=384,
        help="Vector dimension"
    )
    
    parser.add_argument(
        "--test_query",
        type=str,
        default="artificial intelligence",
        help="Test query for index validation"
    )
    
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Set up logging
    setup_logging(args.log_level)
    
    try:
        # Create index builder
        builder = IndexBuilder(
            storage_path=args.storage_path,
            index_type=args.index_type,
            dimension=args.dimension
        )
        
        # Build index
        success = builder.build_index()
        
        if not success:
            print("❌ Index building failed!")
            sys.exit(1)
        
        # Test index
        test_success = builder.test_index(args.test_query)
        
        if test_success:
            print("\n" + "="*50)
            print("✅ FAISS INDEX BUILT SUCCESSFULLY!")
            print("="*50)
            print(f"Storage path: {args.storage_path}")
            print(f"Index type: {args.index_type}")
            print(f"Dimension: {args.dimension}")
            print("\nNext steps:")
            print("1. The vector index is ready for semantic search")
            print("2. Run the research agent to query your documents")
            print("3. Use the CLI interface for interactive queries")
        else:
            print("⚠️  Index built but test failed")
            
    except Exception as e:
        logging.error(f"Index building failed: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()