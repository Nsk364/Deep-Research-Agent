"""
Retrieval engine for semantic search and information gathering.

This module provides efficient retrieval mechanisms with ranking,
filtering, and result optimization capabilities.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
import numpy as np
from collections import defaultdict

from .data_models import TextChunk, SearchResult
from .vector_database import FAISSVectorDatabase
from .embedding_generator import EmbeddingGenerator


@dataclass
class RetrievalConfig:
    """Configuration for retrieval operations."""
    
    top_k: int = 10  # Number of results to retrieve
    similarity_threshold: float = 0.1  # Minimum similarity score
    max_chunks_per_document: int = 3  # Max chunks from same document
    enable_reranking: bool = True  # Enable result reranking
    diversity_threshold: float = 0.8  # Threshold for diversity filtering
    boost_recent: bool = False  # Boost more recent documents
    boost_factor: float = 1.1  # Boost factor for recent documents


class RetrievalEngine:
    """Handles semantic search and retrieval operations."""
    
    def __init__(self, 
                 vector_db: FAISSVectorDatabase,
                 embedding_generator: EmbeddingGenerator,
                 config: RetrievalConfig = None):
        """
        Initialize retrieval engine.
        
        Args:
            vector_db: FAISS vector database instance
            embedding_generator: Embedding generator for queries
            config: Retrieval configuration
        """
        self.vector_db = vector_db
        self.embedding_generator = embedding_generator
        self.config = config or RetrievalConfig()
        self.logger = logging.getLogger(__name__)
    
    def search(self, 
               query: str, 
               top_k: int = None,
               filters: Dict[str, Any] = None) -> List[SearchResult]:
        """
        Perform semantic search for a query.
        
        Args:
            query: Search query string
            top_k: Number of results to return (overrides config)
            filters: Optional filters to apply
            
        Returns:
            List of SearchResult objects
        """
        if not query.strip():
            self.logger.warning("Empty query provided")
            return []
        
        # Use provided top_k or config default
        k = top_k or self.config.top_k
        
        try:
            # Generate query embedding
            query_embedding = self.embedding_generator.generate_query_embedding(query)
            
            # Perform vector search
            raw_results = self.vector_db.search(
                query_vector=query_embedding,
                k=k * 2,  # Get more results for filtering/reranking
                threshold=self.config.similarity_threshold
            )
            
            if not raw_results:
                self.logger.info("No results found for query")
                return []
            
            # Apply filters
            if filters:
                raw_results = self._apply_filters(raw_results, filters)
            
            # Apply diversity filtering
            if self.config.diversity_threshold < 1.0:
                raw_results = self._apply_diversity_filter(raw_results)
            
            # Limit chunks per document
            if self.config.max_chunks_per_document > 0:
                raw_results = self._limit_chunks_per_document(raw_results)
            
            # Rerank results if enabled
            if self.config.enable_reranking:
                raw_results = self._rerank_results(raw_results, query)
            
            # Apply boost factors
            if self.config.boost_recent:
                raw_results = self._apply_recency_boost(raw_results)
            
            # Sort by final score and limit results
            raw_results.sort(key=lambda x: x.similarity_score, reverse=True)
            final_results = raw_results[:k]
            
            self.logger.info(f"Retrieved {len(final_results)} results for query: '{query[:50]}...'")
            return final_results
            
        except Exception as e:
            self.logger.error(f"Search failed for query '{query}': {e}")
            return []
    
    def multi_query_search(self, 
                          queries: List[str], 
                          top_k: int = None,
                          merge_strategy: str = "union") -> List[SearchResult]:
        """
        Perform search across multiple queries.
        
        Args:
            queries: List of query strings
            top_k: Number of results to return
            merge_strategy: How to merge results ("union", "intersection", "weighted")
            
        Returns:
            Merged list of SearchResult objects
        """
        if not queries:
            return []
        
        k = top_k or self.config.top_k
        
        # Get results for each query
        all_results = []
        for i, query in enumerate(queries):
            results = self.search(query, top_k=k)
            
            # Add query index for tracking
            for result in results:
                result.query_index = i
                result.query_text = query
            
            all_results.append(results)
        
        # Merge results based on strategy
        if merge_strategy == "union":
            merged = self._merge_union(all_results)
        elif merge_strategy == "intersection":
            merged = self._merge_intersection(all_results)
        elif merge_strategy == "weighted":
            merged = self._merge_weighted(all_results, queries)
        else:
            raise ValueError(f"Unknown merge strategy: {merge_strategy}")
        
        # Sort and limit final results
        merged.sort(key=lambda x: x.similarity_score, reverse=True)
        return merged[:k]
    
    def search_with_context(self, 
                           query: str, 
                           context_chunks: List[TextChunk],
                           top_k: int = None) -> List[SearchResult]:
        """
        Search with additional context chunks for better relevance.
        
        Args:
            query: Search query
            context_chunks: Additional context chunks to consider
            top_k: Number of results to return
            
        Returns:
            List of SearchResult objects
        """
        # Perform regular search
        results = self.search(query, top_k)
        
        if not context_chunks:
            return results
        
        # Get embeddings for context chunks
        context_embeddings = []
        for chunk in context_chunks:
            if chunk.embedding is not None:
                context_embeddings.append(chunk.embedding)
        
        if not context_embeddings:
            return results
        
        # Calculate context similarity and boost relevant results
        query_embedding = self.embedding_generator.generate_query_embedding(query)
        context_avg = np.mean(context_embeddings, axis=0)
        
        # Boost results that are similar to context
        for result in results:
            if result.chunk.embedding is not None:
                context_similarity = np.dot(result.chunk.embedding, context_avg)
                result.similarity_score *= (1 + 0.1 * context_similarity)  # Small boost
        
        # Re-sort results
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results
    
    def _apply_filters(self, 
                      results: List[SearchResult], 
                      filters: Dict[str, Any]) -> List[SearchResult]:
        """Apply metadata filters to results."""
        filtered_results = []
        
        for result in results:
            include = True
            
            for filter_key, filter_value in filters.items():
                # Check document metadata
                doc_meta = result.document_metadata
                chunk_meta = result.chunk.metadata
                
                # Check if filter matches
                if filter_key in doc_meta:
                    if isinstance(filter_value, list):
                        if doc_meta[filter_key] not in filter_value:
                            include = False
                            break
                    else:
                        if doc_meta[filter_key] != filter_value:
                            include = False
                            break
                elif filter_key in chunk_meta:
                    if isinstance(filter_value, list):
                        if chunk_meta[filter_key] not in filter_value:
                            include = False
                            break
                    else:
                        if chunk_meta[filter_key] != filter_value:
                            include = False
                            break
            
            if include:
                filtered_results.append(result)
        
        return filtered_results
    
    def _apply_diversity_filter(self, results: List[SearchResult]) -> List[SearchResult]:
        """Remove very similar results to increase diversity."""
        if len(results) <= 1:
            return results
        
        diverse_results = [results[0]]  # Always include top result
        
        for result in results[1:]:
            is_diverse = True
            
            for existing in diverse_results:
                # Calculate similarity between chunks
                if (result.chunk.embedding is not None and 
                    existing.chunk.embedding is not None):
                    
                    similarity = np.dot(result.chunk.embedding, existing.chunk.embedding)
                    
                    if similarity > self.config.diversity_threshold:
                        is_diverse = False
                        break
            
            if is_diverse:
                diverse_results.append(result)
        
        return diverse_results
    
    def _limit_chunks_per_document(self, results: List[SearchResult]) -> List[SearchResult]:
        """Limit number of chunks from the same document."""
        document_counts = defaultdict(int)
        limited_results = []
        
        for result in results:
            doc_id = result.chunk.document_id
            
            if document_counts[doc_id] < self.config.max_chunks_per_document:
                limited_results.append(result)
                document_counts[doc_id] += 1
        
        return limited_results
    
    def _rerank_results(self, 
                       results: List[SearchResult], 
                       query: str) -> List[SearchResult]:
        """Rerank results using additional scoring factors."""
        # Simple reranking based on text overlap and chunk position
        query_words = set(query.lower().split())
        
        for result in results:
            chunk_words = set(result.chunk.content.lower().split())
            
            # Calculate word overlap
            overlap = len(query_words.intersection(chunk_words))
            overlap_score = overlap / max(len(query_words), 1)
            
            # Boost based on chunk position (earlier chunks might be more important)
            position_boost = 1.0 / (1.0 + result.chunk.chunk_index * 0.1)
            
            # Combine scores
            result.similarity_score *= (1 + 0.1 * overlap_score + 0.05 * position_boost)
        
        return results
    
    def _apply_recency_boost(self, results: List[SearchResult]) -> List[SearchResult]:
        """Apply boost to more recent documents."""
        # This would require timestamp information in metadata
        # For now, just return results as-is
        return results
    
    def _merge_union(self, all_results: List[List[SearchResult]]) -> List[SearchResult]:
        """Merge results using union strategy."""
        seen_chunks = set()
        merged = []
        
        # Flatten all results
        for results in all_results:
            for result in results:
                chunk_id = result.chunk.id
                if chunk_id not in seen_chunks:
                    merged.append(result)
                    seen_chunks.add(chunk_id)
        
        return merged
    
    def _merge_intersection(self, all_results: List[List[SearchResult]]) -> List[SearchResult]:
        """Merge results using intersection strategy."""
        if not all_results:
            return []
        
        # Get chunk IDs from first query
        first_chunk_ids = {result.chunk.id for result in all_results[0]}
        
        # Find intersection with other queries
        for results in all_results[1:]:
            current_chunk_ids = {result.chunk.id for result in results}
            first_chunk_ids = first_chunk_ids.intersection(current_chunk_ids)
        
        # Collect results that appear in all queries
        merged = []
        for results in all_results:
            for result in results:
                if result.chunk.id in first_chunk_ids:
                    merged.append(result)
                    break  # Only add once
        
        return merged
    
    def _merge_weighted(self, 
                       all_results: List[List[SearchResult]], 
                       queries: List[str]) -> List[SearchResult]:
        """Merge results using weighted strategy."""
        chunk_scores = defaultdict(list)
        chunk_results = {}
        
        # Collect scores for each chunk across queries
        for i, results in enumerate(all_results):
            query_weight = 1.0 / (i + 1)  # Decrease weight for later queries
            
            for result in results:
                chunk_id = result.chunk.id
                weighted_score = result.similarity_score * query_weight
                chunk_scores[chunk_id].append(weighted_score)
                chunk_results[chunk_id] = result
        
        # Calculate final scores (average of weighted scores)
        merged = []
        for chunk_id, scores in chunk_scores.items():
            result = chunk_results[chunk_id]
            result.similarity_score = np.mean(scores)
            merged.append(result)
        
        return merged
    
    def get_similar_chunks(self, 
                          chunk: TextChunk, 
                          top_k: int = 5) -> List[SearchResult]:
        """Find chunks similar to a given chunk."""
        if chunk.embedding is None:
            return []
        
        return self.vector_db.search(
            query_vector=chunk.embedding,
            k=top_k + 1,  # +1 to exclude the chunk itself
            threshold=self.config.similarity_threshold
        )[1:]  # Skip first result (the chunk itself)
    
    def get_retrieval_stats(self) -> Dict[str, Any]:
        """Get retrieval engine statistics."""
        db_stats = self.vector_db.get_stats()
        
        return {
            'database_stats': db_stats,
            'config': {
                'top_k': self.config.top_k,
                'similarity_threshold': self.config.similarity_threshold,
                'max_chunks_per_document': self.config.max_chunks_per_document,
                'enable_reranking': self.config.enable_reranking,
                'diversity_threshold': self.config.diversity_threshold
            }
        }