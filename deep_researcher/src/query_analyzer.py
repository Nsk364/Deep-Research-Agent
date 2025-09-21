"""
Query analysis system for understanding and processing user queries.

This module analyzes query complexity, type, and intent to determine
the best approach for information retrieval and response generation.
"""

import re
import logging
from typing import List, Dict, Any, Tuple, Optional
from dataclasses import dataclass
from enum import Enum

from .data_models import QueryAnalysis


class QueryType(Enum):
    """Types of queries the system can handle."""
    SIMPLE_FACTUAL = "simple_factual"  # "What is AI?"
    COMPARISON = "comparison"  # "Compare X and Y"
    EXPLANATION = "explanation"  # "How does X work?"
    LISTING = "listing"  # "List the benefits of X"
    MULTI_STEP = "multi_step"  # Complex queries requiring multiple steps
    DEFINITION = "definition"  # "Define X"
    CAUSE_EFFECT = "cause_effect"  # "What causes X?" or "Effects of X"
    PROS_CONS = "pros_cons"  # "Advantages and disadvantages of X"
    PROCESS = "process"  # "Steps to do X"
    RELATIONSHIP = "relationship"  # "Relationship between X and Y"


@dataclass
class QueryPattern:
    """Pattern for matching query types."""
    pattern: str
    query_type: QueryType
    complexity_score: float
    keywords: List[str]


class QueryAnalyzer:
    """Analyzes user queries to determine processing strategy."""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self._initialize_patterns()
    
    def _initialize_patterns(self):
        """Initialize query patterns for classification."""
        self.patterns = [
            # Simple factual questions
            QueryPattern(
                pattern=r"^(what is|what are|who is|who are|when is|when was|where is|where was)",
                query_type=QueryType.SIMPLE_FACTUAL,
                complexity_score=0.2,
                keywords=["what", "who", "when", "where", "is", "are", "was"]
            ),
            
            # Definitions
            QueryPattern(
                pattern=r"(define|definition of|meaning of|explain what)",
                query_type=QueryType.DEFINITION,
                complexity_score=0.3,
                keywords=["define", "definition", "meaning", "explain what"]
            ),
            
            # Comparisons
            QueryPattern(
                pattern=r"(compare|comparison|versus|vs|difference between|similarities between)",
                query_type=QueryType.COMPARISON,
                complexity_score=0.7,
                keywords=["compare", "comparison", "versus", "vs", "difference", "similarities"]
            ),
            
            # Explanations
            QueryPattern(
                pattern=r"(how does|how do|how can|how to|explain how|why does|why do)",
                query_type=QueryType.EXPLANATION,
                complexity_score=0.6,
                keywords=["how", "why", "explain", "mechanism", "process"]
            ),
            
            # Listings
            QueryPattern(
                pattern=r"(list|enumerate|what are the|name the|types of|kinds of|examples of)",
                query_type=QueryType.LISTING,
                complexity_score=0.4,
                keywords=["list", "enumerate", "types", "kinds", "examples", "categories"]
            ),
            
            # Pros and cons
            QueryPattern(
                pattern=r"(advantages|disadvantages|pros and cons|benefits|drawbacks|positive|negative)",
                query_type=QueryType.PROS_CONS,
                complexity_score=0.6,
                keywords=["advantages", "disadvantages", "pros", "cons", "benefits", "drawbacks"]
            ),
            
            # Cause and effect
            QueryPattern(
                pattern=r"(causes of|effects of|impact of|consequences of|results in|leads to)",
                query_type=QueryType.CAUSE_EFFECT,
                complexity_score=0.5,
                keywords=["causes", "effects", "impact", "consequences", "results", "leads"]
            ),
            
            # Process/steps
            QueryPattern(
                pattern=r"(steps to|process of|procedure for|how to|method for|way to)",
                query_type=QueryType.PROCESS,
                complexity_score=0.5,
                keywords=["steps", "process", "procedure", "method", "way", "approach"]
            ),
            
            # Relationships
            QueryPattern(
                pattern=r"(relationship between|connection between|link between|correlation)",
                query_type=QueryType.RELATIONSHIP,
                complexity_score=0.6,
                keywords=["relationship", "connection", "link", "correlation", "association"]
            )
        ]
    
    def analyze_query(self, query: str) -> QueryAnalysis:
        """
        Analyze a query to determine its type and complexity.
        
        Args:
            query: User query string
            
        Returns:
            QueryAnalysis object with analysis results
        """
        if not query or not query.strip():
            return QueryAnalysis(
                original_query=query,
                complexity_score=0.0,
                query_type=QueryType.SIMPLE_FACTUAL.value,
                sub_queries=[],
                suggested_refinements=["Please provide a valid query"]
            )
        
        query_lower = query.lower().strip()
        
        # Determine query type and base complexity
        query_type, base_complexity = self._classify_query(query_lower)
        
        # Calculate final complexity score
        complexity_score = self._calculate_complexity(query_lower, base_complexity)
        
        # Generate sub-queries if complex
        sub_queries = []
        if complexity_score > 0.6:
            sub_queries = self._generate_sub_queries(query, query_type)
        
        # Generate refinement suggestions
        suggested_refinements = self._suggest_refinements(query, query_type, complexity_score)
        
        analysis = QueryAnalysis(
            original_query=query,
            complexity_score=complexity_score,
            query_type=query_type.value,
            sub_queries=sub_queries,
            suggested_refinements=suggested_refinements
        )
        
        self.logger.info(f"Query analysis: type={query_type.value}, complexity={complexity_score:.2f}")
        return analysis
    
    def _classify_query(self, query: str) -> Tuple[QueryType, float]:
        """Classify query type based on patterns."""
        best_match = None
        best_score = 0
        
        for pattern in self.patterns:
            # Check regex pattern
            if re.search(pattern.pattern, query, re.IGNORECASE):
                # Calculate keyword match score
                keyword_matches = sum(1 for keyword in pattern.keywords if keyword in query)
                score = keyword_matches / len(pattern.keywords)
                
                if score > best_score:
                    best_score = score
                    best_match = pattern
        
        if best_match:
            return best_match.query_type, best_match.complexity_score
        
        # Default classification
        return QueryType.SIMPLE_FACTUAL, 0.3
    
    def _calculate_complexity(self, query: str, base_complexity: float) -> float:
        """Calculate query complexity based on various factors."""
        complexity = base_complexity
        
        # Length factor
        word_count = len(query.split())
        if word_count > 15:
            complexity += 0.2
        elif word_count > 10:
            complexity += 0.1
        
        # Multiple questions
        question_marks = query.count('?')
        if question_marks > 1:
            complexity += 0.2
        
        # Conjunction words indicating complexity
        complex_conjunctions = ['and', 'but', 'however', 'moreover', 'furthermore', 'additionally']
        conjunction_count = sum(1 for conj in complex_conjunctions if conj in query)
        complexity += conjunction_count * 0.1
        
        # Multiple topics (simple heuristic)
        potential_topics = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query)
        if len(potential_topics) > 2:
            complexity += 0.1
        
        # Comparative words
        comparative_words = ['compare', 'contrast', 'versus', 'vs', 'difference', 'similarity']
        if any(word in query for word in comparative_words):
            complexity += 0.2
        
        # Temporal complexity
        temporal_words = ['history', 'evolution', 'development', 'timeline', 'over time']
        if any(word in query for word in temporal_words):
            complexity += 0.15
        
        # Cap complexity at 1.0
        return min(complexity, 1.0)
    
    def _generate_sub_queries(self, query: str, query_type: QueryType) -> List[str]:
        """Generate sub-queries for complex queries."""
        sub_queries = []
        
        if query_type == QueryType.COMPARISON:
            # Extract entities to compare
            entities = self._extract_entities(query)
            if len(entities) >= 2:
                for entity in entities:
                    sub_queries.append(f"What is {entity}?")
                    sub_queries.append(f"What are the characteristics of {entity}?")
        
        elif query_type == QueryType.EXPLANATION:
            # Break down explanation into components
            if "how does" in query.lower():
                topic = self._extract_main_topic(query)
                if topic:
                    sub_queries.extend([
                        f"What is {topic}?",
                        f"What are the components of {topic}?",
                        f"What is the process of {topic}?"
                    ])
        
        elif query_type == QueryType.PROS_CONS:
            topic = self._extract_main_topic(query)
            if topic:
                sub_queries.extend([
                    f"What are the advantages of {topic}?",
                    f"What are the disadvantages of {topic}?",
                    f"What are the benefits of {topic}?",
                    f"What are the drawbacks of {topic}?"
                ])
        
        elif query_type == QueryType.MULTI_STEP:
            # For very complex queries, break into logical components
            sentences = re.split(r'[.!?]+', query)
            for sentence in sentences:
                sentence = sentence.strip()
                if sentence and len(sentence) > 10:
                    sub_queries.append(sentence + "?")
        
        return sub_queries[:5]  # Limit to 5 sub-queries
    
    def _extract_entities(self, query: str) -> List[str]:
        """Extract potential entities from query (simple approach)."""
        # Look for capitalized words/phrases
        entities = re.findall(r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b', query)
        
        # Also look for quoted terms
        quoted = re.findall(r'"([^"]*)"', query)
        entities.extend(quoted)
        
        # Remove common words
        common_words = {'The', 'This', 'That', 'What', 'How', 'Why', 'When', 'Where'}
        entities = [e for e in entities if e not in common_words]
        
        return list(set(entities))  # Remove duplicates
    
    def _extract_main_topic(self, query: str) -> Optional[str]:
        """Extract the main topic from a query."""
        # Simple approach: look for nouns after common question words
        patterns = [
            r'(?:what is|what are|how does|how do|explain)\s+([^?]+)',
            r'(?:advantages|disadvantages|benefits|drawbacks)\s+of\s+([^?]+)',
            r'(?:tell me about|information about)\s+([^?]+)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, query, re.IGNORECASE)
            if match:
                topic = match.group(1).strip()
                # Clean up the topic
                topic = re.sub(r'\s+', ' ', topic)
                return topic
        
        return None
    
    def _suggest_refinements(self, 
                           query: str, 
                           query_type: QueryType, 
                           complexity: float) -> List[str]:
        """Suggest query refinements to improve results."""
        suggestions = []
        
        # General suggestions based on complexity
        if complexity < 0.3:
            suggestions.append("Consider adding more specific details to your query")
        elif complexity > 0.8:
            suggestions.append("Consider breaking this into smaller, more focused questions")
        
        # Type-specific suggestions
        if query_type == QueryType.COMPARISON:
            suggestions.append("Specify the aspects you want to compare (e.g., cost, efficiency, features)")
        
        elif query_type == QueryType.EXPLANATION:
            suggestions.append("Specify the level of detail you need (basic overview or technical details)")
        
        elif query_type == QueryType.LISTING:
            suggestions.append("Specify how many items you want or any particular criteria")
        
        # Check for vague terms
        vague_terms = ['thing', 'stuff', 'something', 'anything', 'everything']
        if any(term in query.lower() for term in vague_terms):
            suggestions.append("Replace vague terms with more specific concepts")
        
        # Check for missing context
        if len(query.split()) < 5:
            suggestions.append("Provide more context about what you're looking for")
        
        return suggestions[:3]  # Limit to 3 suggestions
    
    def is_complex_query(self, query: str) -> bool:
        """Determine if a query requires multi-step processing."""
        analysis = self.analyze_query(query)
        return analysis.complexity_score > 0.6
    
    def get_query_keywords(self, query: str) -> List[str]:
        """Extract important keywords from a query."""
        # Remove common stop words
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
            'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'being',
            'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could',
            'should', 'may', 'might', 'can', 'what', 'how', 'why', 'when', 'where'
        }
        
        # Extract words
        words = re.findall(r'\b[a-zA-Z]+\b', query.lower())
        
        # Filter out stop words and short words
        keywords = [word for word in words if word not in stop_words and len(word) > 2]
        
        return keywords
    
    def suggest_related_queries(self, query: str) -> List[str]:
        """Suggest related queries that might be helpful."""
        analysis = self.analyze_query(query)
        related = []
        
        # Extract main topic
        topic = self._extract_main_topic(query)
        
        if topic:
            related.extend([
                f"What are the applications of {topic}?",
                f"What are the challenges with {topic}?",
                f"What is the future of {topic}?",
                f"How is {topic} used in industry?"
            ])
        
        # Add type-specific related queries
        if analysis.query_type == QueryType.DEFINITION.value:
            if topic:
                related.extend([
                    f"Examples of {topic}",
                    f"History of {topic}",
                    f"Types of {topic}"
                ])
        
        return related[:5]  # Limit to 5 suggestions