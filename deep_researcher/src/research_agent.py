from .config import EMBEDDING_MODEL_NAME, EMBEDDING_CACHE_DIR, EMBEDDING_BATCH_SIZE, EMBEDDING_DEVICE, TRANSFORMER_MODEL_NAME, TRANSFORMER_CACHE_DIR, TRANSFORMER_DEVICE, TRANSFORMER_MAX_LENGTH, TRANSFORMER_TEMPERATURE, VECTOR_DB_PATH, DOCUMENT_METADATA_PATH, CHUNKS_METADATA_PATH
"""
Main Research Agent orchestrator.

This module coordinates all components of the Deep Researcher system
to provide comprehensive research capabilities with multi-step reasoning.
"""

import logging
from typing import List, Dict, Any, Optional
from pathlib import Path
import time

from .data_models import ResearchResult, QueryAnalysis
from .query_analyzer import QueryAnalyzer
from .vector_database import FAISSVectorDatabase
from .retrieval_engine import RetrievalEngine, RetrievalConfig
from .embedding_generator import EmbeddingGenerator
from .multi_step_reasoner import MultiStepReasoner
from .response_synthesizer import ResponseSynthesizer
from .local_transformer import LocalTransformerModel


class ResearchAgent:
    """Main orchestrator for the Deep Researcher system."""
    
    def __init__(self, 
                 storage_path: str = None,
                 model_name: str = None,
                 transformer_model: str = None,
                 enable_transformer: bool = False):
        """
        Initialize the Research Agent.
        
        Args:
            storage_path: Path to storage directory
            model_name: Embedding model name
            transformer_model: Local transformer model name
            enable_transformer: Whether to load transformer model
        """
        from pathlib import Path
        self.model_name = model_name or EMBEDDING_MODEL_NAME
        self.transformer_model_name = transformer_model or TRANSFORMER_MODEL_NAME
        self.enable_transformer = enable_transformer
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.query_analyzer = None
        self.vector_db = None
        self.embedding_generator = None
        self.retrieval_engine = None
        self.multi_step_reasoner = None
        self.response_synthesizer = None
        self.transformer_model = None
        
        # System state
        self.is_initialized = False
        self.initialization_error = None
        
        # Initialize the system
        self.vector_index_path = Path(VECTOR_DB_PATH).resolve()  # Use absolute path for vector index
        self.storage_path = self.vector_index_path.parent  # Set storage path based on vector index path
        self._initialize_system()
    
    def _initialize_system(self):
        """Initialize all system components."""
        try:
            self.logger.info("Initializing Deep Researcher Agent...")
            
            # 1. Initialize Query Analyzer
            self.logger.info("Loading query analyzer...")
            self.query_analyzer = QueryAnalyzer()

            self.vector_db = FAISSVectorDatabase(
                storage_path=str(self.vector_index_path),  # Use absolute vector index path
                dimension=384  # Default for all-MiniLM-L6-v2
            )

            # Load existing index
            try:
                self.vector_db.load_index()
                self.logger.info(f"Loaded vector index with {self.vector_db.get_stats()['total_vectors']} vectors")
            except Exception as e:
                self.logger.warning(f"Could not load vector index: {e}")
                self.logger.info("Vector database initialized but no index loaded")

            # 3. Initialize Embedding Generator
            self.logger.info("Loading embedding generator...")
            self.embedding_generator = EmbeddingGenerator(
                model_name=self.model_name,
                cache_dir=str(self.storage_path / "models")
            )

            # 4. Initialize Retrieval Engine
            self.logger.info("Setting up retrieval engine...")
            retrieval_config = RetrievalConfig(
                top_k=10,
                similarity_threshold=0.1,
                max_chunks_per_document=3,
                enable_reranking=True,
                diversity_threshold=0.8
            )
            
            self.retrieval_engine = RetrievalEngine(
                vector_db=self.vector_db,
                embedding_generator=self.embedding_generator,
                config=retrieval_config
            )
            
            # 5. Initialize Multi-Step Reasoner
            self.logger.info("Setting up multi-step reasoner...")
            self.multi_step_reasoner = MultiStepReasoner(
                query_analyzer=self.query_analyzer,
                retrieval_engine=self.retrieval_engine,
                max_steps=10,
                min_confidence=0.3
            )
            
            # 6. Initialize Transformer Model (optional)
            if self.enable_transformer:
                try:
                    self.logger.info("Loading local transformer model...")
                    self.transformer_model = LocalTransformerModel(
                        model_name=self.transformer_model_name or "distilgpt2",
                        cache_dir=str(self.storage_path / "models" / "transformers"),
                        max_length=256,
                        temperature=0.7
                    )
                    self.logger.info("Transformer model loaded successfully")
                except Exception as e:
                    self.logger.warning(f"Failed to load transformer model: {e}")
                    self.transformer_model = None
            
            # 7. Initialize Response Synthesizer
            self.logger.info("Setting up response synthesizer...")
            self.response_synthesizer = ResponseSynthesizer(
                transformer_model=self.transformer_model,
                max_sources=5,
                min_confidence=0.2
            )
            
            self.is_initialized = True
            self.logger.info("Deep Researcher Agent initialized successfully!")
            
        except Exception as e:
            self.initialization_error = str(e)
            self.logger.error(f"Failed to initialize Research Agent: {e}")
            raise
    
    def research(self, query: str, use_multi_step: bool = None) -> ResearchResult:
        """
        Conduct research for a given query.
        
        Args:
            query: User query
            use_multi_step: Force multi-step reasoning (auto-detect if None)
            
        Returns:
            ResearchResult with comprehensive response
        """
        if not self.is_initialized:
            return ResearchResult(
                query=query,
                response=f"System not initialized: {self.initialization_error}",
                sources=[],
                reasoning_steps=["System initialization failed"],
                confidence_score=0.0
            )
        
        start_time = time.time()
        
        try:
            self.logger.info(f"Starting research for query: '{query}'")
            
            # Analyze query complexity
            analysis = self.query_analyzer.analyze_query(query)
            
            # Determine if multi-step reasoning is needed
            if use_multi_step is None:
                use_multi_step = analysis.complexity_score > 0.6
            
            if use_multi_step:
                self.logger.info("Using multi-step reasoning approach")
                result = self.multi_step_reasoner.reason(query)
            else:
                self.logger.info("Using direct retrieval approach")
                result = self._simple_research(query, analysis)
            
            # Add timing information
            processing_time = time.time() - start_time
            result.reasoning_steps.append(f"Total processing time: {processing_time:.2f} seconds")
            
            self.logger.info(f"Research completed in {processing_time:.2f}s with confidence: {result.confidence_score:.2f}")
            return result
            
        except Exception as e:
            self.logger.error(f"Research failed for query '{query}': {e}")
            
            # Return error result
            return ResearchResult(
                query=query,
                response=f"Research failed due to an error: {str(e)}",
                sources=[],
                reasoning_steps=[f"Error during research: {str(e)}"],
                confidence_score=0.1
            )
    
    def _simple_research(self, query: str, analysis: QueryAnalysis) -> ResearchResult:
        """Conduct simple research without multi-step reasoning."""
        # Retrieve relevant information
        search_results = self.retrieval_engine.search(query, top_k=5)
        
        # Synthesize response
        reasoning_steps = [
            f"Query analysis: type={analysis.query_type}, complexity={analysis.complexity_score:.2f}",
            f"Retrieved {len(search_results)} relevant sources",
            "Used direct synthesis approach"
        ]
        
        result = self.response_synthesizer.synthesize_response(
            query=query,
            sources=search_results,
            reasoning_steps=reasoning_steps
        )
        
        return result
    
    def ask_follow_up(self, 
                     original_query: str, 
                     follow_up_query: str,
                     previous_result: ResearchResult = None) -> ResearchResult:
        """
        Ask a follow-up question with context from previous research.
        
        Args:
            original_query: Original query for context
            follow_up_query: Follow-up question
            previous_result: Previous research result for context
            
        Returns:
            ResearchResult for follow-up query
        """
        try:
            self.logger.info(f"Processing follow-up: '{follow_up_query}'")
            
            # Use context from previous result if available
            context_chunks = []
            if previous_result and previous_result.sources:
                context_chunks = [source.chunk for source in previous_result.sources[:3]]
            
            # Perform contextual search
            if context_chunks:
                search_results = self.retrieval_engine.search_with_context(
                    query=follow_up_query,
                    context_chunks=context_chunks,
                    top_k=5
                )
            else:
                search_results = self.retrieval_engine.search(follow_up_query, top_k=5)
            
            # Synthesize response with context
            reasoning_steps = [
                f"Follow-up to: '{original_query}'",
                f"Using context from {len(context_chunks)} previous sources" if context_chunks else "No previous context available",
                f"Retrieved {len(search_results)} relevant sources for follow-up"
            ]
            
            result = self.response_synthesizer.synthesize_response(
                query=follow_up_query,
                sources=search_results,
                reasoning_steps=reasoning_steps
            )
            
            return result
            
        except Exception as e:
            self.logger.error(f"Follow-up research failed: {e}")
            return ResearchResult(
                query=follow_up_query,
                response=f"Follow-up research failed: {str(e)}",
                sources=[],
                reasoning_steps=[f"Error in follow-up: {str(e)}"],
                confidence_score=0.1
            )
    
    def suggest_related_queries(self, query: str) -> List[str]:
        """
        Suggest related queries based on the input query.
        
        Args:
            query: Original query
            
        Returns:
            List of suggested related queries
        """
        try:
            # Use query analyzer for suggestions
            suggestions = self.query_analyzer.suggest_related_queries(query)
            
            # Add suggestions based on available content
            analysis = self.query_analyzer.analyze_query(query)
            if analysis.suggested_refinements:
                suggestions.extend(analysis.suggested_refinements)
            
            return suggestions[:5]  # Limit to 5 suggestions
            
        except Exception as e:
            self.logger.error(f"Failed to generate suggestions: {e}")
            return []
    
    def get_system_status(self) -> Dict[str, Any]:
        """Get comprehensive system status."""
        status = {
            'initialized': self.is_initialized,
            'initialization_error': self.initialization_error,
            'components': {}
        }
        
        if self.is_initialized:
            try:
                # Vector database stats
                if self.vector_db:
                    status['components']['vector_database'] = self.vector_db.get_stats()
                
                # Embedding generator info
                if self.embedding_generator:
                    status['components']['embedding_generator'] = self.embedding_generator.get_model_info()
                
                # Retrieval engine stats
                if self.retrieval_engine:
                    status['components']['retrieval_engine'] = self.retrieval_engine.get_retrieval_stats()
                
                # Transformer model info
                if self.transformer_model:
                    status['components']['transformer_model'] = self.transformer_model.get_model_info()
                
                # Response synthesizer stats
                if self.response_synthesizer:
                    status['components']['response_synthesizer'] = self.response_synthesizer.get_synthesis_stats()
                
            except Exception as e:
                status['status_error'] = str(e)
        
        return status
    
    def reload_index(self) -> bool:
        """
        Reload the vector index (useful after adding new documents).
        
        Returns:
            True if successful, False otherwise
        """
        try:
            if self.vector_db:
                self.vector_db.load_index()
                self.logger.info("Vector index reloaded successfully")
                return True
            return False
        except Exception as e:
            self.logger.error(f"Failed to reload index: {e}")
            return False
    
    def clear_cache(self):
        """Clear embedding and model caches."""
        try:
            if self.embedding_generator:
                self.embedding_generator.clear_cache()
                self.logger.info("Embedding cache cleared")
        except Exception as e:
            self.logger.error(f"Failed to clear cache: {e}")
    
    def shutdown(self):
        """Shutdown the research agent and cleanup resources."""
        try:
            self.logger.info("Shutting down Research Agent...")
            
            # Clear references to models to free memory
            self.transformer_model = None
            self.embedding_generator = None
            self.vector_db = None
            
            self.is_initialized = False
            self.logger.info("Research Agent shutdown complete")
            
        except Exception as e:
            self.logger.error(f"Error during shutdown: {e}")


def create_research_agent(storage_path: str = "./storage",
                         enable_transformer: bool = False,
                         transformer_model: str = None) -> ResearchAgent:
    """
    Factory function to create a Research Agent.
    
    Args:
        storage_path: Path to storage directory
        enable_transformer: Whether to enable transformer model
        transformer_model: Specific transformer model to use
        
    Returns:
        Initialized ResearchAgent instance
    """
    return ResearchAgent(
        storage_path=storage_path,
        enable_transformer=enable_transformer,
        transformer_model=transformer_model
    )