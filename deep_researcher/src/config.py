"""
Central configuration for Deep Researcher Agent.
Edit this file to change model names, cache paths, and other global options.
"""

# Embedding model configuration
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
import os
EMBEDDING_CACHE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../storage/models"))
EMBEDDING_BATCH_SIZE = 32
EMBEDDING_DEVICE = None  # 'cpu', 'cuda', or None for auto-detect

# Transformer model configuration
TRANSFORMER_MODEL_NAME = "distilgpt2"
TRANSFORMER_CACHE_DIR = "models/transformers"
TRANSFORMER_DEVICE = None  # 'cpu', 'cuda', or None for auto-detect
TRANSFORMER_MAX_LENGTH = 512
TRANSFORMER_TEMPERATURE = 0.7

# Storage paths
VECTOR_DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../storage/vector_index"))
DOCUMENT_METADATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../storage/documents_metadata.json"))
CHUNKS_METADATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "../storage/chunks_metadata.json"))

# Other global options
LOG_LEVEL = "INFO"
