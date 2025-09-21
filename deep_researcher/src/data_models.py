"""
Core data models for the Deep Researcher Agent.

This module defines the fundamental data structures used throughout
the system for documents, embeddings, search results, and research outputs.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional, Any
import numpy as np


@dataclass
class Document:
    """Represents a source document in the system."""
    
    id: str
    content: str
    metadata: Dict[str, Any]
    file_path: str
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        """Validate document data after initialization."""
        if not self.id:
            raise ValueError("Document ID cannot be empty")
        if not self.content.strip():
            raise ValueError("Document content cannot be empty")


@dataclass
class TextChunk:
    """Represents a chunk of text from a document with optional embedding."""
    
    id: str
    content: str
    document_id: str
    chunk_index: int
    embedding: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        """Validate chunk data after initialization."""
        if not self.id:
            raise ValueError("Chunk ID cannot be empty")
        if not self.content.strip():
            raise ValueError("Chunk content cannot be empty")
        if self.chunk_index < 0:
            raise ValueError("Chunk index must be non-negative")


@dataclass
class SearchResult:
    """Represents a search result with similarity score and metadata."""
    
    chunk: TextChunk
    similarity_score: float
    document_metadata: Dict[str, Any]
    
    def __post_init__(self):
        """Validate search result data."""
        if not 0.0 <= self.similarity_score <= 1.0:
            raise ValueError("Similarity score must be between 0.0 and 1.0")


@dataclass
class ResearchResult:
    """Represents the final result of a research query."""
    
    query: str
    response: str
    sources: List[SearchResult]
    reasoning_steps: List[str] = field(default_factory=list)
    confidence_score: float = 0.0
    timestamp: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        """Validate research result data."""
        if not self.query.strip():
            raise ValueError("Query cannot be empty")
        if not self.response.strip():
            raise ValueError("Response cannot be empty")
        if not 0.0 <= self.confidence_score <= 1.0:
            raise ValueError("Confidence score must be between 0.0 and 1.0")


@dataclass
class QueryAnalysis:
    """Represents the analysis of a user query."""
    
    original_query: str
    complexity_score: float
    query_type: str  # 'simple', 'complex', 'multi_step'
    sub_queries: List[str] = field(default_factory=list)
    suggested_refinements: List[str] = field(default_factory=list)


@dataclass
class ConversationContext:
    """Maintains context for interactive conversations."""
    
    session_id: str
    query_history: List[str] = field(default_factory=list)
    response_history: List[str] = field(default_factory=list)
    context_embeddings: List[np.ndarray] = field(default_factory=list)
    created_at: datetime = field(default_factory=datetime.now)


# Base interfaces for system components
class DocumentProcessor:
    """Base interface for document processing operations."""
    
    def load_documents(self, data_path: str) -> List[Document]:
        """Load documents from the specified path."""
        raise NotImplementedError
    
    def chunk_text(self, document: Document) -> List[TextChunk]:
        """Split document into manageable chunks."""
        raise NotImplementedError
    
    def generate_embeddings(self, chunks: List[TextChunk]) -> List[TextChunk]:
        """Generate embeddings for text chunks."""
        raise NotImplementedError


class VectorDatabase:
    """Base interface for vector storage and retrieval."""
    
    def create_index(self, dimension: int) -> None:
        """Create a new vector index."""
        raise NotImplementedError
    
    def add_vectors(self, chunks: List[TextChunk]) -> None:
        """Add vectors to the index."""
        raise NotImplementedError
    
    def search(self, query_vector: np.ndarray, k: int) -> List[SearchResult]:
        """Search for similar vectors."""
        raise NotImplementedError
    
    def save_index(self, path: str) -> None:
        """Save index to disk."""
        raise NotImplementedError
    
    def load_index(self, path: str) -> None:
        """Load index from disk."""
        raise NotImplementedError


class QueryProcessor:
    """Base interface for query processing and analysis."""
    
    def analyze_query(self, query: str) -> QueryAnalysis:
        """Analyze query complexity and type."""
        raise NotImplementedError
    
    def decompose_query(self, query: str) -> List[str]:
        """Break complex queries into sub-queries."""
        raise NotImplementedError
    
    def execute_research(self, query: str) -> ResearchResult:
        """Execute complete research workflow."""
        raise NotImplementedError