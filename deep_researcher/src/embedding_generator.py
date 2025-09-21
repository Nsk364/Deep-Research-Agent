"""
Local embedding generation using sentence-transformers.

Provides offline embedding generation capabilities using pre-trained
sentence transformer models, with caching and batch processing support.
"""

import os
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from tqdm import tqdm

try:
    # Set environment variable to avoid TensorFlow warnings
    import os
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError as e:
    SentenceTransformer = None
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print(f"Warning: sentence-transformers not available: {e}")
except Exception as e:
    SentenceTransformer = None
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    print(f"Warning: Error loading sentence-transformers: {e}")

from .data_models import TextChunk


class EmbeddingGenerator:
    """Handles local embedding generation using sentence-transformers."""
    
    FALLBACK_MODELS = [
        "all-MiniLM-L12-v2",
        "paraphrase-MiniLM-L6-v2",
        "paraphrase-MiniLM-L3-v2"
    ]

    def __init__(self, 
            model_name: str = None, 
            cache_dir: str = None,
            batch_size: int = None,
            device: str = None):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the sentence-transformer model
            cache_dir: Directory to cache models and embeddings
            batch_size: Batch size for processing multiple texts
            device: Device to use ('cpu', 'cuda', or None for auto-detect)
        """
        if not SENTENCE_TRANSFORMERS_AVAILABLE or SentenceTransformer is None:
            raise ImportError("sentence-transformers is not available. Please install it and download the required model files for offline use.")

        # Use config defaults if not provided
        from .config import EMBEDDING_MODEL_NAME, EMBEDDING_CACHE_DIR, EMBEDDING_BATCH_SIZE, EMBEDDING_DEVICE
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        from pathlib import Path
        # Ensure all assignments are inside __init__
        self.cache_dir = Path(cache_dir).expanduser() if cache_dir else Path(EMBEDDING_CACHE_DIR).expanduser()
        self.batch_size = batch_size or EMBEDDING_BATCH_SIZE
        self.device = device or EMBEDDING_DEVICE

        # Initialize logger
        import logging
        self.logger = logging.getLogger(__name__)

        model_path = self.cache_dir / self.model_name.replace('/', '_')
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model '{self.model_name}' not found locally at '{model_path}'. "
                "Please download the model manually using 'from sentence_transformers import SentenceTransformer; SentenceTransformer('<model_name>')' on a machine with internet access, then copy the model folder to this path for offline use."
            )
        self.model = None
        self.embedding_dim = None
        self._load_model()
        # Cache for embeddings
        self.embedding_cache = {}
        self._load_embedding_cache()
        self.model = None
        self.embedding_dim = None
        self._load_model()
        
        # Cache for embeddings
        self.embedding_cache = {}
        self._load_embedding_cache()
    
    def _load_model(self):
        """Load the sentence transformer model."""
        try:
            self.logger.info(f"Loading model: {self.model_name}")
            
            # Create cache directory if it doesn't exist
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            
            # Load model with caching
            model_cache_path = self.cache_dir / "sentence_transformers"
            
            self.model = SentenceTransformer(
                self.model_name,
                cache_folder=str(model_cache_path),
                device=self.device
            )
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            self.logger.info(
                f"Model loaded successfully. Embedding dimension: {self.embedding_dim}"
            )
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            self._try_fallback_models()
    
    def _try_fallback_models(self):
        """Try loading fallback models if primary model fails."""
        for fallback_model in self.FALLBACK_MODELS:
            try:
                self.logger.info(f"Trying fallback model: {fallback_model}")
                
                self.model = SentenceTransformer(
                    fallback_model,
                    cache_folder=str(self.cache_dir / "sentence_transformers"),
                    device=self.device
                )
                
                self.model_name = fallback_model
                self.embedding_dim = self.model.get_sentence_embedding_dimension()
                
                self.logger.info(f"Fallback model loaded: {fallback_model}")
                return
                
            except Exception as e:
                self.logger.warning(f"Fallback model {fallback_model} failed: {e}")
                continue
        
        raise RuntimeError("Failed to load any sentence transformer model")
    
    def generate_embeddings(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """
        Generate embeddings for a list of text chunks.
        
        Args:
            chunks: List of TextChunk objects
            
        Returns:
            List of TextChunk objects with embeddings added
        """
        if not chunks:
            return chunks
        
        self.logger.info(f"Generating embeddings for {len(chunks)} chunks")
        
        # Separate chunks that need embeddings
        chunks_to_process = []
        processed_chunks = []
        
        for chunk in chunks:
            cache_key = self._get_cache_key(chunk.content)
            
            if cache_key in self.embedding_cache:
                # Use cached embedding
                chunk.embedding = self.embedding_cache[cache_key]
                processed_chunks.append(chunk)
            else:
                chunks_to_process.append(chunk)
        
        if chunks_to_process:
            # Generate new embeddings
            texts = [chunk.content for chunk in chunks_to_process]
            
            # Process in batches with progress bar
            all_embeddings = []
            
            for i in tqdm(range(0, len(texts), self.batch_size), 
                         desc="Generating embeddings"):
                batch_texts = texts[i:i + self.batch_size]
                
                try:
                    batch_embeddings = self.model.encode(
                        batch_texts,
                        convert_to_numpy=True,
                        show_progress_bar=False
                    )
                    all_embeddings.extend(batch_embeddings)
                    
                except Exception as e:
                    self.logger.error(f"Failed to generate embeddings for batch {i}: {e}")
                    # Create zero embeddings as fallback
                    zero_embedding = np.zeros(self.embedding_dim)
                    all_embeddings.extend([zero_embedding] * len(batch_texts))
            
            # Assign embeddings to chunks and cache them
            for chunk, embedding in zip(chunks_to_process, all_embeddings):
                chunk.embedding = embedding
                
                # Cache the embedding
                cache_key = self._get_cache_key(chunk.content)
                self.embedding_cache[cache_key] = embedding
                
                processed_chunks.append(chunk)
        
        # Save updated cache
        self._save_embedding_cache()
        
        self.logger.info(f"Successfully generated embeddings for {len(chunks)} chunks")
        return processed_chunks
    
    def generate_query_embedding(self, query: str) -> np.ndarray:
        """
        Generate embedding for a single query string.
        
        Args:
            query: Query text
            
        Returns:
            Numpy array containing the embedding
        """
        if not query.strip():
            raise ValueError("Query cannot be empty")
        
        cache_key = self._get_cache_key(query)
        
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
        
        try:
            embedding = self.model.encode(
                query,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            
            # Cache the embedding
            self.embedding_cache[cache_key] = embedding
            self._save_embedding_cache()
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Failed to generate query embedding: {e}")
            raise
    
    def _get_cache_key(self, text: str) -> str:
        """Generate a cache key for text content."""
        import hashlib
        
        # Create hash of text content and model name
        content = f"{self.model_name}:{text}"
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    def _load_embedding_cache(self):
        """Load embedding cache from disk."""
        cache_file = self.cache_dir / f"embedding_cache_{self.model_name.replace('/', '_')}.pkl"
        
        if cache_file.exists():
            try:
                with open(cache_file, 'rb') as f:
                    self.embedding_cache = pickle.load(f)
                self.logger.info(f"Loaded {len(self.embedding_cache)} cached embeddings")
            except Exception as e:
                self.logger.warning(f"Failed to load embedding cache: {e}")
                self.embedding_cache = {}
        else:
            self.embedding_cache = {}
    
    def _save_embedding_cache(self):
        """Save embedding cache to disk."""
        cache_file = self.cache_dir / f"embedding_cache_{self.model_name.replace('/', '_')}.pkl"
        
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump(self.embedding_cache, f)
        except Exception as e:
            self.logger.warning(f"Failed to save embedding cache: {e}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the loaded model."""
        return {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dim,
            'device': str(self.model.device) if self.model else None,
            'cache_size': len(self.embedding_cache),
            'cache_dir': str(self.cache_dir)
        }
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self.embedding_cache = {}
        cache_file = self.cache_dir / f"embedding_cache_{self.model_name.replace('/', '_')}.pkl"
        
        if cache_file.exists():
            cache_file.unlink()
        
        self.logger.info("Embedding cache cleared")
    
    def precompute_embeddings(self, texts: List[str]) -> List[np.ndarray]:
        """
        Precompute embeddings for a list of texts.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embedding arrays
        """
        embeddings = []
        
        for i in tqdm(range(0, len(texts), self.batch_size), 
                     desc="Precomputing embeddings"):
            batch_texts = texts[i:i + self.batch_size]
            
            batch_embeddings = self.model.encode(
                batch_texts,
                convert_to_numpy=True,
                show_progress_bar=False
            )
            
            embeddings.extend(batch_embeddings)
        
        return embeddings