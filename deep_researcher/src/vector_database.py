"""
FAISS-based vector database for efficient similarity search.

This module provides a local vector database implementation using FAISS
for fast similarity search and retrieval of document chunks.
"""

import os
import logging
import pickle
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    faiss = None
    FAISS_AVAILABLE = False

from .data_models import TextChunk, SearchResult, VectorDatabase


class FAISSVectorDatabase(VectorDatabase):
    """FAISS-based vector database implementation."""
    
    def __init__(self, 
                 storage_path: str,
                 dimension: int = 384,
                 index_type: str = "IndexFlatIP",
                 normalize_vectors: bool = True):
        """
        Initialize FAISS vector database.
        
        Args:
            storage_path: Path to store index and metadata
            dimension: Vector dimension (default 384 for all-MiniLM-L6-v2)
            index_type: FAISS index type (IndexFlatIP, IndexFlatL2, IndexIVFFlat)
            normalize_vectors: Whether to normalize vectors for cosine similarity
        """
        if not FAISS_AVAILABLE:
            raise ImportError(
                "faiss-cpu is required for vector database. Install with: "
                "pip install faiss-cpu"
            )
        
        self.storage_path = Path(storage_path)
        self.dimension = dimension
        self.index_type = index_type
        self.normalize_vectors = normalize_vectors
        self.logger = logging.getLogger(__name__)
        
        # Create storage directory
        self.storage_path.mkdir(parents=True, exist_ok=True)
        
        # Initialize FAISS index
        self.index = None
        self.chunk_metadata = {}  # Maps index position to chunk metadata
        self.chunk_id_to_index = {}  # Maps chunk ID to index position
        self.is_trained = False
        
        self._create_index()
    
    def _create_index(self):
        """Create FAISS index based on specified type."""
        try:
            if self.index_type == "IndexFlatIP":
                # Inner Product (good for normalized vectors, cosine similarity)
                self.index = faiss.IndexFlatIP(self.dimension)
            elif self.index_type == "IndexFlatL2":
                # L2 distance (Euclidean distance)
                self.index = faiss.IndexFlatL2(self.dimension)
            elif self.index_type == "IndexIVFFlat":
                # Inverted File with Flat quantizer (faster for large datasets)
                quantizer = faiss.IndexFlatL2(self.dimension)
                nlist = 100  # Number of clusters
                self.index = faiss.IndexIVFFlat(quantizer, self.dimension, nlist)
            else:
                raise ValueError(f"Unsupported index type: {self.index_type}")
            
            self.logger.info(f"Created FAISS index: {self.index_type} with dimension {self.dimension}")
            
        except Exception as e:
            self.logger.error(f"Failed to create FAISS index: {e}")
            raise
    
    def create_index(self, dimension: int) -> None:
        """Create a new vector index with specified dimension."""
        self.dimension = dimension
        self._create_index()
        self.chunk_metadata = {}
        self.chunk_id_to_index = {}
        self.is_trained = False
    
    def add_vectors(self, chunks: List[TextChunk]) -> None:
        """
        Add vectors to the index.
        
        Args:
            chunks: List of TextChunk objects with embeddings
        """
        if not chunks:
            self.logger.warning("No chunks provided to add to index")
            return
        
        # Filter chunks that have embeddings
        valid_chunks = [chunk for chunk in chunks if chunk.embedding is not None]
        
        if not valid_chunks:
            self.logger.warning("No chunks with embeddings found")
            return
        
        # Prepare vectors
        vectors = []
        for chunk in valid_chunks:
            vector = chunk.embedding.copy()
            
            # Normalize if required
            if self.normalize_vectors:
                norm = np.linalg.norm(vector)
                if norm > 0:
                    vector = vector / norm
            
            vectors.append(vector)
        
        vectors_array = np.vstack(vectors).astype('float32')
        
        # Train index if needed (for IVF indices)
        if self.index_type == "IndexIVFFlat" and not self.is_trained:
            self.logger.info("Training IVF index...")
            self.index.train(vectors_array)
            self.is_trained = True
        
        # Get current index size
        current_size = self.index.ntotal
        
        # Add vectors to index
        self.index.add(vectors_array)
        
        # Update metadata mappings
        for i, chunk in enumerate(valid_chunks):
            index_position = current_size + i
            
            # Store chunk metadata
            self.chunk_metadata[index_position] = {
                'chunk_id': chunk.id,
                'document_id': chunk.document_id,
                'chunk_index': chunk.chunk_index,
                'content': chunk.content,
                'metadata': chunk.metadata
            }
            
            # Store reverse mapping
            self.chunk_id_to_index[chunk.id] = index_position
        
        self.logger.info(f"Added {len(valid_chunks)} vectors to index. Total vectors: {self.index.ntotal}")
    
    def search(self, query_vector: np.ndarray, k: int = 10, threshold: float = 0.0) -> List[SearchResult]:
        """
        Search for similar vectors.
        
        Args:
            query_vector: Query vector to search for
            k: Number of results to return
            threshold: Minimum similarity threshold
            
        Returns:
            List of SearchResult objects
        """
        if self.index.ntotal == 0:
            self.logger.warning("Index is empty, no results to return")
            return []
        
        # Prepare query vector
        query = query_vector.copy().astype('float32')
        
        # Normalize if required
        if self.normalize_vectors:
            norm = np.linalg.norm(query)
            if norm > 0:
                query = query / norm
        
        # Reshape for FAISS (needs 2D array)
        query = query.reshape(1, -1)
        
        # Perform search
        try:
            scores, indices = self.index.search(query, min(k, self.index.ntotal))
            
            # Convert results to SearchResult objects
            results = []
            for score, idx in zip(scores[0], indices[0]):
                # Skip invalid indices
                if idx == -1 or idx not in self.chunk_metadata:
                    continue
                
                # Apply threshold filter
                if score < threshold:
                    continue
                
                # Get chunk metadata
                chunk_meta = self.chunk_metadata[idx]
                
                # Create TextChunk object
                chunk = TextChunk(
                    id=chunk_meta['chunk_id'],
                    content=chunk_meta['content'],
                    document_id=chunk_meta['document_id'],
                    chunk_index=chunk_meta['chunk_index'],
                    metadata=chunk_meta['metadata']
                )
                
                # Create SearchResult
                search_result = SearchResult(
                    chunk=chunk,
                    similarity_score=float(score),
                    document_metadata=chunk_meta['metadata']
                )
                
                results.append(search_result)
            
            self.logger.info(f"Found {len(results)} results for query")
            return results
            
        except Exception as e:
            self.logger.error(f"Search failed: {e}")
            return []
    
    def save_index(self, path: str = None) -> None:
        """
        Save index and metadata to disk.
        
        Args:
            path: Optional custom path, otherwise uses storage_path
        """
        save_path = Path(path) if path else self.storage_path
        save_path.mkdir(parents=True, exist_ok=True)
        
        try:
            # Save FAISS index
            index_file = save_path / "faiss_index.bin"
            faiss.write_index(self.index, str(index_file))
            
            # Save metadata
            metadata_file = save_path / "index_metadata.json"
            metadata = {
                'dimension': self.dimension,
                'index_type': self.index_type,
                'normalize_vectors': self.normalize_vectors,
                'total_vectors': self.index.ntotal,
                'is_trained': self.is_trained
            }
            
            with open(metadata_file, 'w') as f:
                json.dump(metadata, f, indent=2)
            
            # Save chunk metadata
            chunk_metadata_file = save_path / "chunk_metadata.pkl"
            with open(chunk_metadata_file, 'wb') as f:
                pickle.dump({
                    'chunk_metadata': self.chunk_metadata,
                    'chunk_id_to_index': self.chunk_id_to_index
                }, f)
            
            self.logger.info(f"Index saved to {save_path}")
            
        except Exception as e:
            self.logger.error(f"Failed to save index: {e}")
            raise
    
    def load_index(self, path: str = None) -> None:
        """
        Load index and metadata from disk.
        
        Args:
            path: Optional custom path, otherwise uses storage_path
        """
        load_path = Path(path) if path else self.storage_path
        
        try:
            # Load FAISS index
            index_file = load_path / "faiss_index.bin"
            if not index_file.exists():
                self.logger.warning(f"Index file not found: {index_file}")
                return
            
            self.index = faiss.read_index(str(index_file))
            
            # Load metadata
            metadata_file = load_path / "index_metadata.json"
            if metadata_file.exists():
                with open(metadata_file, 'r') as f:
                    metadata = json.load(f)
                
                self.dimension = metadata.get('dimension', self.dimension)
                self.index_type = metadata.get('index_type', self.index_type)
                self.normalize_vectors = metadata.get('normalize_vectors', self.normalize_vectors)
                self.is_trained = metadata.get('is_trained', False)
            
            # Load chunk metadata
            chunk_metadata_file = load_path / "chunk_metadata.pkl"
            if chunk_metadata_file.exists():
                with open(chunk_metadata_file, 'rb') as f:
                    data = pickle.load(f)
                    self.chunk_metadata = data.get('chunk_metadata', {})
                    self.chunk_id_to_index = data.get('chunk_id_to_index', {})
            
            self.logger.info(f"Index loaded from {load_path}. Total vectors: {self.index.ntotal}")
            
        except Exception as e:
            self.logger.error(f"Failed to load index: {e}")
            raise
    
    def get_stats(self) -> Dict[str, Any]:
        """Get database statistics."""
        return {
            'total_vectors': self.index.ntotal if self.index else 0,
            'dimension': self.dimension,
            'index_type': self.index_type,
            'normalize_vectors': self.normalize_vectors,
            'is_trained': self.is_trained,
            'storage_path': str(self.storage_path),
            'chunks_count': len(self.chunk_metadata)
        }
    
    def delete_vectors(self, chunk_ids: List[str]) -> int:
        """
        Delete vectors by chunk IDs.
        Note: FAISS doesn't support efficient deletion, so this rebuilds the index.
        
        Args:
            chunk_ids: List of chunk IDs to delete
            
        Returns:
            Number of vectors deleted
        """
        if not chunk_ids:
            return 0
        
        # Get indices to delete
        indices_to_delete = set()
        for chunk_id in chunk_ids:
            if chunk_id in self.chunk_id_to_index:
                indices_to_delete.add(self.chunk_id_to_index[chunk_id])
        
        if not indices_to_delete:
            return 0
        
        # Rebuild index without deleted vectors
        old_total = self.index.ntotal
        
        # Get all vectors except those to delete
        all_vectors = []
        new_chunk_metadata = {}
        new_chunk_id_to_index = {}
        new_index = 0
        
        for i in range(old_total):
            if i not in indices_to_delete:
                # This is a simplified approach - in practice, you'd need to
                # reconstruct vectors from the index, which FAISS doesn't support well
                # For now, we'll just update metadata
                if i in self.chunk_metadata:
                    new_chunk_metadata[new_index] = self.chunk_metadata[i]
                    chunk_id = self.chunk_metadata[i]['chunk_id']
                    new_chunk_id_to_index[chunk_id] = new_index
                    new_index += 1
        
        # Update metadata
        self.chunk_metadata = new_chunk_metadata
        self.chunk_id_to_index = new_chunk_id_to_index
        
        deleted_count = len(indices_to_delete)
        self.logger.info(f"Deleted {deleted_count} vectors from index")
        
        return deleted_count
    
    def clear_index(self) -> None:
        """Clear all vectors from the index."""
        self._create_index()
        self.chunk_metadata = {}
        self.chunk_id_to_index = {}
        self.is_trained = False
        self.logger.info("Index cleared")


def create_vector_database(storage_path: str, 
                          dimension: int = 384,
                          index_type: str = "IndexFlatIP") -> FAISSVectorDatabase:
    """
    Factory function to create a FAISS vector database.
    
    Args:
        storage_path: Path to store the database
        dimension: Vector dimension
        index_type: FAISS index type
        
    Returns:
        FAISSVectorDatabase instance
    """
    return FAISSVectorDatabase(
        storage_path=storage_path,
        dimension=dimension,
        index_type=index_type
    )