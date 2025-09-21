"""
Multi-step reasoning engine for complex query processing.

This module breaks down complex queries into manageable sub-queries,
executes them iteratively, and synthesizes comprehensive responses.
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum
import re

from .data_models import SearchResult, ResearchResult
from .query_analyzer import QueryAnalyzer, QueryType
from .retrieval_engine import RetrievalEngine


class ReasoningStep(Enum):
    """Types of reasoning steps."""
    DECOMPOSE = "decompose"  # Break down complex query
    RETRIEVE = "retrieve"    # Retrieve information
    ANALYZE = "analyze"      # Analyze retrieved information
    SYNTHESIZE = "synthesize"  # Combine information
    VALIDATE = "validate"    # Validate conclusions


@dataclass
class ReasoningContext:
    """Context for multi-step reasoning process."""
    original_query: str
    current_step: ReasoningStep
    sub_queries: List[str] = field(default_factory=list)
    retrieved_results: Dict[str, List[SearchResult]] = field(default_factory=dict)
    intermediate_conclusions: List[str] = field(default_factory=list)
    reasoning_trace: List[str] = field(default_factory=list)
    confidence_scores: List[float] = field(default_factory=list)


class MultiStepReasoner:
    """Handles complex multi-step reasoning for research queries."""
    
    def __init__(self, 
                 query_analyzer: QueryAnalyzer,
                 retrieval_engine: RetrievalEngine,
                 max_steps: int = 10,
                 min_confidence: float = 0.3):
        """
        Initialize multi-step reasoner.
        
        Args:
            query_analyzer: Query analysis component
            retrieval_engine: Information retrieval component
            max_steps: Maximum reasoning steps
            min_confidence: Minimum confidence threshold
        """
        self.query_analyzer = query_analyzer
        self.retrieval_engine = retrieval_engine
        self.max_steps = max_steps
        self.min_confidence = min_confidence
        self.logger = logging.getLogger(__name__)
    
    def reason(self, query: str) -> ResearchResult:
        """
        Execute multi-step reasoning for a complex query.
        
        Args:
            query: User query to process
            
        Returns:
            ResearchResult with comprehensive response
        """
        self.logger.info(f"Starting multi-step reasoning for: '{query}'")
        
        # Initialize reasoning context
        context = ReasoningContext(
            original_query=query,
            current_step=ReasoningStep.DECOMPOSE
        )
        
        try:
            # Step 1: Analyze and decompose query
            context = self._decompose_query(context)
            
            # Step 2: Execute sub-queries and retrieve information
            context = self._retrieve_information(context)
            
            # Step 3: Analyze retrieved information
            context = self._analyze_information(context)
            
            # Step 4: Synthesize comprehensive response
            context = self._synthesize_response(context)
            
            # Step 5: Validate and finalize
            context = self._validate_response(context)
            
            # Create final research result
            result = self._create_research_result(context)
            
            self.logger.info(f"Multi-step reasoning completed with confidence: {result.confidence_score:.2f}")
            return result
            
        except Exception as e:
            self.logger.error(f"Multi-step reasoning failed: {e}")
            
            # Fallback to simple retrieval
            fallback_results = self.retrieval_engine.search(query, top_k=5)
            
            return ResearchResult(
                query=query,
                response=f"I encountered an error during complex reasoning. Here's what I found: {self._simple_synthesis(fallback_results)}",
                sources=fallback_results,
                reasoning_steps=[f"Error in multi-step reasoning: {str(e)}", "Fallback to simple search"],
                confidence_score=0.3
            )
    
    def _decompose_query(self, context: ReasoningContext) -> ReasoningContext:
        """Decompose complex query into sub-queries."""
        context.current_step = ReasoningStep.DECOMPOSE
        context.reasoning_trace.append("Analyzing query complexity and structure")
        
        # Analyze the query
        analysis = self.query_analyzer.analyze_query(context.original_query)
        
        if analysis.complexity_score > 0.6:
            # Use analyzer's sub-queries if available
            if analysis.sub_queries:
                context.sub_queries = analysis.sub_queries
            else:
                # Generate sub-queries based on query type
                context.sub_queries = self._generate_sub_queries_by_type(
                    context.original_query, 
                    QueryType(analysis.query_type)
                )
        else:
            # Simple query - use as single sub-query
            context.sub_queries = [context.original_query]
        
        context.reasoning_trace.append(f"Decomposed into {len(context.sub_queries)} sub-queries")
        self.logger.info(f"Generated {len(context.sub_queries)} sub-queries")
        
        return context
    
    def _generate_sub_queries_by_type(self, query: str, query_type: QueryType) -> List[str]:
        """Generate sub-queries based on query type."""
        sub_queries = []
        
        if query_type == QueryType.COMPARISON:
            entities = self._extract_comparison_entities(query)
            if len(entities) >= 2:
                for entity in entities:
                    sub_queries.extend([
                        f"What is {entity}?",
                        f"What are the key features of {entity}?",
                        f"What are the advantages of {entity}?",
                        f"What are the disadvantages of {entity}?"
                    ])
                sub_queries.append(f"How do {' and '.join(entities)} differ?")
        
        elif query_type == QueryType.EXPLANATION:
            topic = self._extract_main_topic(query)
            if topic:
                sub_queries.extend([
                    f"What is {topic}?",
                    f"How does {topic} work?",
                    f"What are the components of {topic}?",
                    f"What are examples of {topic}?"
                ])
        
        elif query_type == QueryType.PROS_CONS:
            topic = self._extract_main_topic(query)
            if topic:
                sub_queries.extend([
                    f"What is {topic}?",
                    f"What are the benefits of {topic}?",
                    f"What are the drawbacks of {topic}?",
                    f"What are the challenges with {topic}?"
                ])
        
        elif query_type == QueryType.CAUSE_EFFECT:
            if "causes of" in query.lower():
                topic = query.lower().replace("causes of", "").strip()
                sub_queries.extend([
                    f"What is {topic}?",
                    f"What factors contribute to {topic}?",
                    f"What are the main causes of {topic}?"
                ])
            elif "effects of" in query.lower():
                topic = query.lower().replace("effects of", "").strip()
                sub_queries.extend([
                    f"What is {topic}?",
                    f"What happens when {topic} occurs?",
                    f"What are the consequences of {topic}?"
                ])
        
        elif query_type == QueryType.PROCESS:
            topic = self._extract_main_topic(query)
            if topic:
                sub_queries.extend([
                    f"What is {topic}?",
                    f"What are the steps in {topic}?",
                    f"What is required for {topic}?",
                    f"What are best practices for {topic}?"
                ])
        
        # If no specific sub-queries generated, break down by keywords
        if not sub_queries:
            keywords = self.query_analyzer.get_query_keywords(query)
            for keyword in keywords[:3]:  # Limit to top 3 keywords
                sub_queries.append(f"What is {keyword}?")
        
        return sub_queries[:6]  # Limit to 6 sub-queries
    
    def _retrieve_information(self, context: ReasoningContext) -> ReasoningContext:
        """Retrieve information for each sub-query."""
        context.current_step = ReasoningStep.RETRIEVE
        context.reasoning_trace.append("Retrieving information for sub-queries")
        
        for i, sub_query in enumerate(context.sub_queries):
            self.logger.info(f"Processing sub-query {i+1}/{len(context.sub_queries)}: {sub_query}")
            
            # Retrieve results for this sub-query
            results = self.retrieval_engine.search(sub_query, top_k=3)
            context.retrieved_results[sub_query] = results
            
            # Calculate confidence for this retrieval
            if results:
                avg_score = sum(r.similarity_score for r in results) / len(results)
                context.confidence_scores.append(avg_score)
            else:
                context.confidence_scores.append(0.0)
            
            context.reasoning_trace.append(f"Retrieved {len(results)} results for: {sub_query}")
        
        return context
    
    def _analyze_information(self, context: ReasoningContext) -> ReasoningContext:
        """Analyze retrieved information for patterns and insights."""
        context.current_step = ReasoningStep.ANALYZE
        context.reasoning_trace.append("Analyzing retrieved information")
        
        # Group results by document to identify key sources
        document_frequency = {}
        all_results = []
        
        for sub_query, results in context.retrieved_results.items():
            for result in results:
                doc_id = result.chunk.document_id
                document_frequency[doc_id] = document_frequency.get(doc_id, 0) + 1
                all_results.append(result)
        
        # Identify most relevant documents
        top_documents = sorted(document_frequency.items(), key=lambda x: x[1], reverse=True)
        
        # Extract key themes and concepts
        key_concepts = self._extract_key_concepts(all_results)
        
        # Generate intermediate conclusions
        context.intermediate_conclusions = self._generate_intermediate_conclusions(
            context.original_query,
            context.retrieved_results,
            key_concepts
        )
        
        context.reasoning_trace.append(f"Identified {len(key_concepts)} key concepts")
        context.reasoning_trace.append(f"Generated {len(context.intermediate_conclusions)} intermediate conclusions")
        
        return context
    
    def _synthesize_response(self, context: ReasoningContext) -> ReasoningContext:
        """Synthesize comprehensive response from analyzed information."""
        context.current_step = ReasoningStep.SYNTHESIZE
        context.reasoning_trace.append("Synthesizing comprehensive response")
        
        # Collect all relevant information
        all_content = []
        for results in context.retrieved_results.values():
            for result in results:
                all_content.append(result.chunk.content)
        
        # Generate structured response based on query type
        analysis = self.query_analyzer.analyze_query(context.original_query)
        query_type = QueryType(analysis.query_type)
        
        response = self._generate_structured_response(
            context.original_query,
            query_type,
            context.intermediate_conclusions,
            all_content
        )
        
        context.final_response = response
        context.reasoning_trace.append("Generated structured response")
        
        return context
    
    def _validate_response(self, context: ReasoningContext) -> ReasoningContext:
        """Validate and refine the response."""
        context.current_step = ReasoningStep.VALIDATE
        context.reasoning_trace.append("Validating response quality")
        
        # Calculate overall confidence
        if context.confidence_scores:
            context.overall_confidence = sum(context.confidence_scores) / len(context.confidence_scores)
        else:
            context.overall_confidence = 0.3
        
        # Adjust confidence based on response completeness
        if hasattr(context, 'final_response'):
            response_length = len(context.final_response.split())
            if response_length < 50:
                context.overall_confidence *= 0.8  # Reduce confidence for short responses
            elif response_length > 200:
                context.overall_confidence = min(context.overall_confidence * 1.1, 1.0)  # Boost for comprehensive responses
        
        context.reasoning_trace.append(f"Final confidence: {context.overall_confidence:.2f}")
        
        return context
    
    def _create_research_result(self, context: ReasoningContext) -> ResearchResult:
        """Create final research result from reasoning context."""
        # Collect all sources
        all_sources = []
        for results in context.retrieved_results.values():
            all_sources.extend(results)
        
        # Remove duplicates while preserving order
        seen_chunks = set()
        unique_sources = []
        for source in all_sources:
            if source.chunk.id not in seen_chunks:
                unique_sources.append(source)
                seen_chunks.add(source.chunk.id)
        
        return ResearchResult(
            query=context.original_query,
            response=getattr(context, 'final_response', "Unable to generate response"),
            sources=unique_sources,
            reasoning_steps=context.reasoning_trace,
            confidence_score=getattr(context, 'overall_confidence', 0.3)
        )
    
    def _extract_comparison_entities(self, query: str) -> List[str]:
        """Extract entities to compare from query."""
        # Look for patterns like "X vs Y", "X and Y", "compare X and Y"
        patterns = [
            r'(\w+(?:\s+\w+)*)\s+(?:vs|versus)\s+(\w+(?:\s+\w+)*)',
            r'compare\s+(\w+(?:\s+\w+)*)\s+and\s+(\w+(?:\s+\w+)*)',
            r'(\w+(?:\s+\w+)*)\s+and\s+(\w+(?:\s+\w+)*)',
            r'difference\s+between\s+(\w+(?:\s+\w+)*)\s+and\s+(\w+(?:\s+\w+)*)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                return [match.group(1).strip(), match.group(2).strip()]
        
        return []
    
    def _extract_main_topic(self, query: str) -> Optional[str]:
        """Extract main topic from query."""
        # Remove question words and extract remaining content
        question_words = ['what', 'how', 'why', 'when', 'where', 'who', 'which']
        words = query.lower().split()
        
        # Find the main noun phrase
        for i, word in enumerate(words):
            if word in question_words and i + 1 < len(words):
                if words[i + 1] in ['is', 'are', 'does', 'do']:
                    # Extract everything after "what is", "how does", etc.
                    topic_words = words[i + 2:]
                    return ' '.join(topic_words).strip('?').strip()
        
        # Fallback: return the query without question words
        filtered_words = [w for w in words if w not in question_words]
        return ' '.join(filtered_words).strip('?').strip()
    
    def _extract_key_concepts(self, results: List[SearchResult]) -> List[str]:
        """Extract key concepts from search results."""
        # Simple approach: find frequently mentioned terms
        word_freq = {}
        
        for result in results:
            words = re.findall(r'\b[a-zA-Z]{4,}\b', result.chunk.content.lower())
            for word in words:
                word_freq[word] = word_freq.get(word, 0) + 1
        
        # Get top concepts (excluding common words)
        common_words = {'that', 'this', 'with', 'from', 'they', 'have', 'been', 'were', 'will', 'would', 'could', 'should'}
        
        top_concepts = []
        for word, freq in sorted(word_freq.items(), key=lambda x: x[1], reverse=True):
            if word not in common_words and freq > 1:
                top_concepts.append(word)
        
        return top_concepts[:10]  # Return top 10 concepts
    
    def _generate_intermediate_conclusions(self, 
                                        query: str,
                                        retrieved_results: Dict[str, List[SearchResult]],
                                        key_concepts: List[str]) -> List[str]:
        """Generate intermediate conclusions from retrieved information."""
        conclusions = []
        
        # Analyze each sub-query's results
        for sub_query, results in retrieved_results.items():
            if results:
                # Extract main points from top result
                top_result = results[0]
                content = top_result.chunk.content
                
                # Simple extraction of key sentences
                sentences = re.split(r'[.!?]+', content)
                key_sentence = None
                
                for sentence in sentences:
                    sentence = sentence.strip()
                    if len(sentence) > 20 and any(concept in sentence.lower() for concept in key_concepts[:3]):
                        key_sentence = sentence
                        break
                
                if key_sentence:
                    conclusions.append(f"Regarding '{sub_query}': {key_sentence}")
        
        return conclusions
    
    def _generate_structured_response(self, 
                                    query: str,
                                    query_type: QueryType,
                                    conclusions: List[str],
                                    all_content: List[str]) -> str:
        """Generate structured response based on query type."""
        
        if query_type == QueryType.COMPARISON:
            return self._generate_comparison_response(query, conclusions, all_content)
        elif query_type == QueryType.EXPLANATION:
            return self._generate_explanation_response(query, conclusions, all_content)
        elif query_type == QueryType.PROS_CONS:
            return self._generate_pros_cons_response(query, conclusions, all_content)
        elif query_type == QueryType.LISTING:
            return self._generate_listing_response(query, conclusions, all_content)
        else:
            return self._generate_general_response(query, conclusions, all_content)
    
    def _generate_comparison_response(self, query: str, conclusions: List[str], content: List[str]) -> str:
        """Generate comparison response."""
        response = f"Based on the available information, here's a comparison addressing your query: '{query}'\n\n"
        
        # Group conclusions by entity if possible
        for conclusion in conclusions:
            response += f"• {conclusion}\n"
        
        response += "\nKey differences and similarities have been identified from the source materials."
        return response
    
    def _generate_explanation_response(self, query: str, conclusions: List[str], content: List[str]) -> str:
        """Generate explanation response."""
        response = f"Here's an explanation for: '{query}'\n\n"
        
        for i, conclusion in enumerate(conclusions, 1):
            response += f"{i}. {conclusion}\n"
        
        return response
    
    def _generate_pros_cons_response(self, query: str, conclusions: List[str], content: List[str]) -> str:
        """Generate pros and cons response."""
        response = f"Here are the advantages and disadvantages regarding: '{query}'\n\n"
        
        advantages = []
        disadvantages = []
        
        for conclusion in conclusions:
            if any(word in conclusion.lower() for word in ['advantage', 'benefit', 'positive', 'good']):
                advantages.append(conclusion)
            elif any(word in conclusion.lower() for word in ['disadvantage', 'drawback', 'negative', 'problem']):
                disadvantages.append(conclusion)
        
        if advantages:
            response += "Advantages:\n"
            for adv in advantages:
                response += f"• {adv}\n"
        
        if disadvantages:
            response += "\nDisadvantages:\n"
            for dis in disadvantages:
                response += f"• {dis}\n"
        
        return response
    
    def _generate_listing_response(self, query: str, conclusions: List[str], content: List[str]) -> str:
        """Generate listing response."""
        response = f"Here's a list addressing: '{query}'\n\n"
        
        for i, conclusion in enumerate(conclusions, 1):
            response += f"{i}. {conclusion}\n"
        
        return response
    
    def _generate_general_response(self, query: str, conclusions: List[str], content: List[str]) -> str:
        """Generate general response."""
        response = f"Based on the available information about: '{query}'\n\n"
        
        for conclusion in conclusions:
            response += f"• {conclusion}\n"
        
        return response
    
    def _simple_synthesis(self, results: List[SearchResult]) -> str:
        """Simple synthesis for fallback cases."""
        if not results:
            return "No relevant information found."
        
        # Take key sentences from top results
        key_info = []
        for result in results[:3]:
            sentences = re.split(r'[.!?]+', result.chunk.content)
            if sentences:
                key_info.append(sentences[0].strip())
        
        return " ".join(key_info)