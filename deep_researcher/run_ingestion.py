"""
Simple script to run the ingestion pipeline.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from ingestion import DocumentIngestionPipeline

def main():
    """Run the ingestion pipeline."""
    try:
        print("Starting Deep Researcher Ingestion Pipeline...")
        
        # Create pipeline
        pipeline = DocumentIngestionPipeline(
            data_path="./data",
            output_path="./storage",
            model_name="all-MiniLM-L6-v2",
            chunk_size=800,  # Increased chunk size for better context
            overlap_size=100  # Increased overlap for better continuity
        )
        
        # Run ingestion
        results = pipeline.run_ingestion()
        
        if "error" in results:
            print(f"Error: {results['error']}")
            return False
        
        # Print results
        print("\n" + "="*50)
        print("INGESTION COMPLETED SUCCESSFULLY!")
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
        
        return True
        
    except Exception as e:
        print(f"Error during ingestion: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    if success:
        print("\n✅ Ingestion completed successfully!")
        print("Next steps:")
        print("1. Check the ./storage directory for processed data")
        print("2. Run the research agent to query your documents")
    else:
        print("\n❌ Ingestion failed!")
        sys.exit(1)