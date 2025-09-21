"""
Document ingestion pipeline for the Deep Researcher Agent.

This script orchestrates the complete document processing workflow:
1. Load documents from the data directory
2. Chunk documents into manageable pieces
3. Generate embeddings using local sentence-transformers
4. Store embeddings in a local FAISS index

Usage:
    python ingestion.py --data_path ./data --output_path ./storage
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List, Dict, Any
import json
import time

# Add src to path for imports
sys.path.append(str(Path(__file__).parent / "src"))

from src.document_loader import DocumentLoader
from src.text_chunker import TextChunker, ChunkingConfig
from src.data_models import Document, TextChunk

# Try to import embedding generators with fallback
try:
    from src.embedding_generator import EmbeddingGenerator
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except Exception as e:
    print(f"Warning: sentence-transformers not available: {e}")
    try:
        from src.simple_embedding_generator import SimpleEmbeddingGenerator as EmbeddingGenerator
        SENTENCE_TRANSFORMERS_AVAILABLE = False
        print("Using simple embedding generator as fallback")
    except Exception as e2:
        print(f"Error: No embedding generator available: {e2}")
        raise ImportError("No embedding generator available")


def setup_logging(log_level: str = "INFO"):
    """Set up logging configuration."""
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('ingestion.log')
        ]
    )


class DocumentIngestionPipeline:
    """Orchestrates the complete document ingestion process."""
    
    def __init__(self, 
                 data_path: str,
                 output_path: str,
                 model_name: str = "all-MiniLM-L6-v2",
                 chunk_size: int = 512,
                 overlap_size: int = 50):
        """
        Initialize the ingestion pipeline.
        
        Args:
            data_path: Path to directory containing documents
            output_path: Path to store processed data and indices
            model_name: Sentence transformer model name
            chunk_size: Target size for text chunks
            overlap_size: Overlap between chunks
        """
        self.data_path = Path(data_path)
        self.output_path = Path(output_path)
        self.model_name = model_name
        
        # Create output directory
        self.output_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize components
        self.document_loader = DocumentLoader()
        
        chunking_config = ChunkingConfig(
            chunk_size=chunk_size,
            overlap_size=overlap_size,
            min_chunk_size=100,
            respect_sentences=True,
            respect_paragraphs=False  # Disable paragraph chunking to get better splits
        )
        self.text_chunker = TextChunker(chunking_config)
        
        self.embedding_generator = EmbeddingGenerator(
            model_name=model_name,
            cache_dir=str(self.output_path / "models"),
            batch_size=32
        )
        
        self.logger = logging.getLogger(__name__)
    
    def run_ingestion(self) -> Dict[str, Any]:
        """
        Run the complete ingestion pipeline.
        
        Returns:
            Dictionary with ingestion statistics and results
        """
        start_time = time.time()
        
        self.logger.info("Starting document ingestion pipeline")
        self.logger.info(f"Data path: {self.data_path}")
        self.logger.info(f"Output path: {self.output_path}")
        self.logger.info(f"Model: {self.model_name}")
        
        # Step 1: Load documents
        self.logger.info("Step 1: Loading documents...")
        documents = self.document_loader.load_documents(str(self.data_path))
        
        if not documents:
            self.logger.error("No documents found to process")
            return {"error": "No documents found"}
        
        self.logger.info(f"Loaded {len(documents)} documents")
        
        # Step 2: Chunk documents
        self.logger.info("Step 2: Chunking documents...")
        all_chunks = []
        
        for document in documents:
            chunks = self.text_chunker.chunk_text(document)
            all_chunks.extend(chunks)
        
        self.logger.info(f"Created {len(all_chunks)} text chunks")
        
        # Step 3: Generate embeddings
        self.logger.info("Step 3: Generating embeddings...")
        chunks_with_embeddings = self.embedding_generator.generate_embeddings(all_chunks)
        
        # Step 4: Save processed data
        self.logger.info("Step 4: Saving processed data...")
        self._save_processed_data(documents, chunks_with_embeddings)
        
        # Calculate statistics
        end_time = time.time()
        processing_time = end_time - start_time
        
        stats = {
            "documents_processed": len(documents),
            "chunks_created": len(chunks_with_embeddings),
            "processing_time_seconds": processing_time,
            "model_info": self.embedding_generator.get_model_info(),
            "chunking_stats": self.text_chunker.get_chunk_statistics(chunks_with_embeddings),
            "output_path": str(self.output_path)
        }
        
        self.logger.info("Ingestion pipeline completed successfully")
        self.logger.info(f"Processing time: {processing_time:.2f} seconds")
        
        return stats
    
    def _save_processed_data(self, documents: List[Document], chunks: List[TextChunk]):
        """Save processed documents and chunks to disk."""
        
        # Save document metadata
        documents_data = []
        for doc in documents:
            # Convert datetime objects in metadata to strings
            serializable_metadata = {}
            for key, value in doc.metadata.items():
                if hasattr(value, 'isoformat'):  # datetime object
                    serializable_metadata[key] = value.isoformat()
                else:
                    serializable_metadata[key] = value
            
            doc_data = {
                "id": doc.id,
                "file_path": doc.file_path,
                "metadata": serializable_metadata,
                "created_at": doc.created_at.isoformat(),
                "content_length": len(doc.content),
                "content_preview": doc.content[:200] + "..." if len(doc.content) > 200 else doc.content
            }
            documents_data.append(doc_data)
        
        documents_file = self.output_path / "documents_metadata.json"
        with open(documents_file, 'w', encoding='utf-8') as f:
            json.dump(documents_data, f, indent=2, ensure_ascii=False)
        
        # Save chunk metadata
        chunks_data = []
        for chunk in chunks:
            # Convert datetime objects in chunk metadata to strings
            serializable_chunk_metadata = {}
            for key, value in chunk.metadata.items():
                if hasattr(value, 'isoformat'):  # datetime object
                    serializable_chunk_metadata[key] = value.isoformat()
                else:
                    serializable_chunk_metadata[key] = value
            
            chunk_data = {
                "id": chunk.id,
                "document_id": chunk.document_id,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "metadata": serializable_chunk_metadata,
                "embedding_shape": chunk.embedding.shape if chunk.embedding is not None else None
            }
            chunks_data.append(chunk_data)
        
        chunks_file = self.output_path / "chunks_metadata.json"
        with open(chunks_file, 'w', encoding='utf-8') as f:
            json.dump(chunks_data, f, indent=2, ensure_ascii=False)
        
        # Save embeddings separately (binary format for efficiency)
        import numpy as np
        
        embeddings = [chunk.embedding for chunk in chunks if chunk.embedding is not None]
        if embeddings:
            embeddings_array = np.vstack(embeddings)
            embeddings_file = self.output_path / "embeddings.npy"
            np.save(embeddings_file, embeddings_array)
        
        self.logger.info(f"Saved metadata for {len(documents)} documents and {len(chunks)} chunks")


def main():
    """Main entry point for the ingestion script."""
    parser = argparse.ArgumentParser(description="Deep Researcher Document Ingestion Pipeline")
    
    parser.add_argument(
        "--data_path",
        type=str,
        default="./data",
        help="Path to directory containing documents to process"
    )
    
    parser.add_argument(
        "--output_path",
        type=str,
        default="./storage",
        help="Path to store processed data and indices"
    )
    
    parser.add_argument(
        "--model_name",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence transformer model name"
    )
    
    parser.add_argument(
        "--chunk_size",
        type=int,
        default=512,
        help="Target size for text chunks (characters)"
    )
    
    parser.add_argument(
        "--overlap_size",
        type=int,
        default=50,
        help="Overlap between chunks (characters)"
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
        # Create and run ingestion pipeline
        pipeline = DocumentIngestionPipeline(
            data_path=args.data_path,
            output_path=args.output_path,
            model_name=args.model_name,
            chunk_size=args.chunk_size,
            overlap_size=args.overlap_size
        )
        
        results = pipeline.run_ingestion()
        
        if "error" in results:
            print(f"Error: {results['error']}")
            sys.exit(1)
        
        # Print summary
        print("\n" + "="*50)
        print("INGESTION COMPLETED SUCCESSFULLY")
        print("="*50)
        print(f"Documents processed: {results['documents_processed']}")
        print(f"Chunks created: {results['chunks_created']}")
        print(f"Processing time: {results['processing_time_seconds']:.2f} seconds")
        print(f"Model used: {results['model_info']['model_name']}")
        print(f"Embedding dimension: {results['model_info']['embedding_dimension']}")
        print(f"Output saved to: {results['output_path']}")
        
        if results.get('chunking_stats'):
            stats = results['chunking_stats']
            print(f"\nChunking Statistics:")
            print(f"  Average chunk length: {stats.get('avg_chunk_length', 0):.0f} characters")
            print(f"  Min/Max chunk length: {stats.get('min_chunk_length', 0)}/{stats.get('max_chunk_length', 0)}")
        
        print("\nNext steps:")
        print("1. Run the research agent to query your documents")
        print("2. Use app.py for interactive querying")
        
    except Exception as e:
        logging.error(f"Ingestion failed: {str(e)}", exc_info=True)
        print(f"Error: {str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()