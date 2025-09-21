"""
Simple embedding generator using only PyTorch transformers.

This is a fallback implementation that avoids TensorFlow dependencies
and uses only the transformers library with PyTorch backend.
"""

import os
import logging
import pickle
from pathlib import Path
from typing import List, Optional, Dict, Any
import numpy as np
from tqdm import tqdm

try:
    import torch
    from transformers import AutoTokenizer, AutoModel
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    torch = None
    AutoTokenizer = None
    AutoModel = None

from .data_models import TextChunk


class SimpleEmbeddingGenerator:
    """Simple embedding generator using transformers library only."""
    
    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    FALLBACK_MODELS = [
        "sentence-transformers/all-MiniLM-L12-v2",
        "sentence-transformers/paraphrase-MiniLM-L6-v2",
        "microsoft/DialoGPT-medium"
    ]
    
    def __init__(self, 
                 model_name: str = None, 
                 cache_dir: str = None,
                 batch_size: int = 16,
                 device: str = None):
        """Initialize the simple embedding generator."""
        
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError(
                "transformers and torch are required. Install with: "
                "pip install torch transformers"
            )
        
        self.model_name = model_name or self.DEFAULT_MODEL
        self.cache_dir = Path(cache_dir) if cache_dir else Path("models")
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.logger = logging.getLogger(__name__)
        
        # Initialize model and tokenizer
        self.tokenizer = None
        self.model = None
        self.embedding_dim = None
        self._load_model()
        
        # Cache for embeddings
        self.embedding_cache = {}
        self._load_embedding_cache()
    
    def _load_model(self):
        """Load the transformer model and tokenizer."""
        try:
            self.logger.info(f"Loading model: {self.model_name}")
            
            # Create cache directory
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            
            # Load tokenizer and model
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir)
            )
            
            self.model = AutoModel.from_pretrained(
                self.model_name,
                cache_dir=str(self.cache_dir)
            )
            
            # Move model to device
            self.model.to(self.device)
            self.model.eval()
            
            # Get embedding dimension
            with torch.no_grad():
                dummy_input = self.tokenizer("test", return_tensors="pt", padding=True, truncation=True)
                dummy_input = {k: v.to(self.device) for k, v in dummy_input.items()}
                dummy_output = self.model(**dummy_input)
                self.embedding_dim = dummy_output.last_hidden_state.shape[-1]
            
            self.logger.info(f"Model loaded successfully. Embedding dimension: {self.embedding_dim}")
            
        except Exception as e:
            self.logger.error(f"Failed to load model {self.model_name}: {e}")
            self._try_fallback_models()
    
    def _try_fallback_models(self):
        """Try loading fallback models."""
        for fallback_model in self.FALLBACK_MODELS:
            try:
                self.logger.info(f"Trying fallback model: {fallback_model}")
                
                self.tokenizer = AutoTokenizer.from_pretrained(
                    fallback_model,
                    cache_dir=str(self.cache_dir)
                )
                
                self.model = AutoModel.from_pretrained(
                    fallback_model,
                    cache_dir=str(self.cache_dir)
                )
                
                self.model.to(self.device)
                self.model.eval()
                
                # Get embedding dimension
                with torch.no_grad():
                    dummy_input = self.tokenizer("test", return_tensors="pt", padding=True, truncation=True)
                    dummy_input = {k: v.to(self.device) for k, v in dummy_input.items()}
                    dummy_output = self.model(**dummy_input)
                    self.embedding_dim = dummy_output.last_hidden_state.shape[-1]
                
                self.model_name = fallback_model
                self.logger.info(f"Fallback model loaded: {fallback_model}")
                return
                
            except Exception as e:
                self.logger.warning(f"Fallback model {fallback_model} failed: {e}")
                continue
        
        raise RuntimeError("Failed to load any transformer model")
    
    def _mean_pooling(self, model_output, attention_mask):
        """Apply mean pooling to get sentence embeddings."""
        token_embeddings = model_output[0]  # First element contains all token embeddings
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        return torch.sum(token_embeddings * input_mask_expanded, 1) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    
    def generate_embeddings(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """Generate embeddings for text chunks."""
        if not chunks:
            return chunks
        
        self.logger.info(f"Generating embeddings for {len(chunks)} chunks")
        
        # Separate chunks that need embeddings
        chunks_to_process = []
        processed_chunks = []
        
        for chunk in chunks:
            cache_key = self._get_cache_key(chunk.content)
            
            if cache_key in self.embedding_cache:
                chunk.embedding = self.embedding_cache[cache_key]
                processed_chunks.append(chunk)
            else:
                chunks_to_process.append(chunk)
        
        if chunks_to_process:
            # Generate new embeddings
            texts = [chunk.content for chunk in chunks_to_process]
            
            # Process in batches
            all_embeddings = []
            
            for i in tqdm(range(0, len(texts), self.batch_size), desc="Generating embeddings"):
                batch_texts = texts[i:i + self.batch_size]
                
                try:
                    # Tokenize
                    encoded_input = self.tokenizer(
                        batch_texts,
                        padding=True,
                        truncation=True,
                        return_tensors='pt',
                        max_length=512
                    )
                    
                    # Move to device
                    encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
                    
                    # Generate embeddings
                    with torch.no_grad():
                        model_output = self.model(**encoded_input)
                        
                        # Apply mean pooling
                        sentence_embeddings = self._mean_pooling(
                            model_output, 
                            encoded_input['attention_mask']
                        )
                        
                        # Normalize embeddings
                        sentence_embeddings = torch.nn.functional.normalize(
                            sentence_embeddings, 
                            p=2, 
                            dim=1
                        )
                        
                        # Convert to numpy
                        batch_embeddings = sentence_embeddings.cpu().numpy()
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
        """Generate embedding for a query string."""
        if not query.strip():
            raise ValueError("Query cannot be empty")
        
        cache_key = self._get_cache_key(query)
        
        if cache_key in self.embedding_cache:
            return self.embedding_cache[cache_key]
        
        try:
            # Tokenize
            encoded_input = self.tokenizer(
                query,
                padding=True,
                truncation=True,
                return_tensors='pt',
                max_length=512
            )
            
            # Move to device
            encoded_input = {k: v.to(self.device) for k, v in encoded_input.items()}
            
            # Generate embedding
            with torch.no_grad():
                model_output = self.model(**encoded_input)
                
                # Apply mean pooling
                sentence_embedding = self._mean_pooling(
                    model_output, 
                    encoded_input['attention_mask']
                )
                
                # Normalize embedding
                sentence_embedding = torch.nn.functional.normalize(
                    sentence_embedding, 
                    p=2, 
                    dim=1
                )
                
                # Convert to numpy
                embedding = sentence_embedding.cpu().numpy().flatten()
            
            # Cache the embedding
            self.embedding_cache[cache_key] = embedding
            self._save_embedding_cache()
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Failed to generate query embedding: {e}")
            raise
    
    def _get_cache_key(self, text: str) -> str:
        """Generate cache key for text."""
        import hashlib
        content = f"{self.model_name}:{text}"
        return hashlib.md5(content.encode('utf-8')).hexdigest()
    
    def _load_embedding_cache(self):
        """Load embedding cache from disk."""
        cache_file = self.cache_dir / f"simple_embedding_cache_{self.model_name.replace('/', '_')}.pkl"
        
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
        cache_file = self.cache_dir / f"simple_embedding_cache_{self.model_name.replace('/', '_')}.pkl"
        
        try:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            with open(cache_file, 'wb') as f:
                pickle.dump(self.embedding_cache, f)
        except Exception as e:
            self.logger.warning(f"Failed to save embedding cache: {e}")
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return {
            'model_name': self.model_name,
            'embedding_dimension': self.embedding_dim,
            'device': self.device,
            'cache_size': len(self.embedding_cache),
            'cache_dir': str(self.cache_dir)
        }