"""
Query suggestion and refinement system.

This module provides intelligent query suggestions, refinements,
and clarifying question generation to improve research outcomes.
"""

import logging
import re
from typing import List, Dict, Any, Optional, Tuple, Set
from collections import Counter, defaultdict
from dataclasses import dataclass

from .data_models import SearchResult, QueryAnalysis
from .query_analyzer import QueryAnalyzer


@dataclass
class QuerySuggestion:
    """Represents a query suggestion with metadata."""
    
    suggestion: str
    confidence: float
    reason: str
    category: str  # 'refinement', 'related', 'clarification', 'expansion'


@dataclass
class RefinementResult:
    """Result of query refinement analysis."""
    
    original_query: str
    suggestions: List[QuerySuggestion]
    clarifying_questions: List[str]
    related_topics: List[str]
    improvement_score: float


class QueryRefinementEngine:
    """Provides intelligent query suggestions and refinements."""
    
    def __init__(self, query_analyzer: QueryAnalyzer = None):
        """
        Initialize query refinement engine.
        
        Args:
            query_analyzer: Query analyzer instance
        """
        self.query_analyzer = query_analyzer or QueryAnalyzer()
        self.logger = logging.getLogger(__name__)
        
        # Knowledge base for suggestions
        self.topic_keywords = self._initialize_topic_keywords()
        self.refinement_patterns = self._initialize_refinement_patterns()
        
        # Cache for performance
        self.suggestion_cache = {}
    
    def _initialize_topic_keywords(self) -> Dict[str, List[str]]:
        """Initialize topic-specific keywords for suggestions."""
        return {
            'artificial_intelligence': [
                'machine learning', 'deep learning', 'neural networks', 'algorithms',
                'natural language processing', 'computer vision', 'robotics',
                'expert systems', 'knowledge representation', 'AI ethics'
            ],
            'renewable_energy': [
                'solar power', 'wind energy', 'hydroelectric', 'geothermal',
                'biomass', 'energy storage', 'grid integration', 'sustainability',
                'carbon footprint', 'energy efficiency'
            ],
            'space_exploration': [
                'Mars missions', 'space technology', 'satellites', 'astronauts',
                'space stations', 'planetary science', 'astrophysics',
                'space colonization', 'rocket technology', 'space debris'
            ],
            'climate_change': [
                'global warming', 'greenhouse gases', 'carbon emissions',
                'climate adaptation', 'mitigation strategies', 'sea level rise',
                'extreme weather', 'climate models', 'Paris agreement'
            ]
        }
    
    def _initialize_refinement_patterns(self) -> List[Dict[str, Any]]:
        """Initialize patterns for query refinement."""
        return [
            {
                'pattern': r'\b(what|who|when|where)\b',
                'suggestion_template': 'Consider asking "how" or "why" for deeper insights',
                'category': 'refinement'
            },
            {
                'pattern': r'\b(good|bad|better|worse)\b',
                'suggestion_template': 'Specify criteria: "more efficient", "cost-effective", "environmentally friendly"',
                'category': 'refinement'
            },
            {
                'pattern': r'\b(compare|comparison)\b',
                'suggestion_template': 'Specify comparison aspects: features, performance, costs, benefits',
                'category': 'refinement'
            },
            {
                'pattern': r'\b(advantages|benefits)\b',
                'suggestion_template': 'Also consider asking about disadvantages or challenges',
                'category': 'expansion'
            },
            {
                'pattern': r'\b(how)\b',
                'suggestion_template': 'Consider asking about specific steps, processes, or mechanisms',
                'category': 'clarification'
            }
        ]
    
    def suggest_query_refinements(self, 
                                query: str,
                                search_results: List[SearchResult] = None,
                                previous_queries: List[str] = None) -> RefinementResult:
        """
        Generate comprehensive query refinement suggestions.
        
        Args:
            query: Original query
            search_results: Previous search results for context
            previous_queries: Previous queries in conversation
            
        Returns:
            RefinementResult with suggestions and analysis
        """
        # Check cache first
        cache_key = f"{query}_{len(search_results or [])}"
        if cache_key in self.suggestion_cache:
            return self.suggestion_cache[cache_key]
        
        self.logger.info(f"Generating refinements for: '{query}'")
        
        # Analyze the query
        analysis = self.query_analyzer.analyze_query(query)
        
        # Generate different types of suggestions
        suggestions = []
        
        # 1. Pattern-based refinements
        pattern_suggestions = self._generate_pattern_suggestions(query, analysis)
        suggestions.extend(pattern_suggestions)
        
        # 2. Topic-based suggestions
        topic_suggestions = self._generate_topic_suggestions(query, search_results)
        suggestions.extend(topic_suggestions)
        
        # 3. Context-based suggestions
        if previous_queries:
            context_suggestions = self._generate_context_suggestions(query, previous_queries)
            suggestions.extend(context_suggestions)
        
        # 4. Result-based suggestions
        if search_results:
            result_suggestions = self._generate_result_based_suggestions(query, search_results)
            suggestions.extend(result_suggestions)
        
        # Generate clarifying questions
        clarifying_questions = self._generate_clarifying_questions(query, analysis)
        
        # Extract related topics
        related_topics = self._extract_related_topics(query, search_results)
        
        # Calculate improvement score
        improvement_score = self._calculate_improvement_score(query, suggestions)
        
        result = RefinementResult(
            original_query=query,
            suggestions=suggestions[:10],  # Limit to top 10
            clarifying_questions=clarifying_questions[:5],
            related_topics=related_topics[:8],
            improvement_score=improvement_score
        )
        
        # Cache result
        self.suggestion_cache[cache_key] = result
        
        return result
    
    def _generate_pattern_suggestions(self, 
                                    query: str, 
                                    analysis: QueryAnalysis) -> List[QuerySuggestion]:
        """Generate suggestions based on query patterns."""
        suggestions = []
        query_lower = query.lower()
        
        for pattern_info in self.refinement_patterns:
            if re.search(pattern_info['pattern'], query_lower):
                suggestion = QuerySuggestion(
                    suggestion=pattern_info['suggestion_template'],
                    confidence=0.7,
                    reason=f"Pattern-based suggestion for query type: {analysis.query_type}",
                    category=pattern_info['category']
                )
                suggestions.append(suggestion)
        
        # Specific refinements based on query type
        if analysis.query_type == 'simple_factual':
            suggestions.append(QuerySuggestion(
                suggestion="Consider asking for examples, applications, or implications",
                confidence=0.8,
                reason="Simple factual queries can be expanded for deeper understanding",
                category='expansion'
            ))
        
        elif analysis.query_type == 'comparison':
            suggestions.append(QuerySuggestion(
                suggestion="Specify the comparison criteria (cost, efficiency, environmental impact, etc.)",
                confidence=0.9,
                reason="Comparisons are more effective with specific criteria",
                category='refinement'
            ))
        
        elif analysis.query_type == 'explanation':
            suggestions.append(QuerySuggestion(
                suggestion="Ask about specific aspects: mechanisms, processes, or real-world examples",
                confidence=0.8,
                reason="Explanations can be focused on specific aspects",
                category='clarification'
            ))
        
        return suggestions
    
    def _generate_topic_suggestions(self, 
                                  query: str, 
                                  search_results: List[SearchResult] = None) -> List[QuerySuggestion]:
        """Generate topic-specific suggestions."""
        suggestions = []
        query_lower = query.lower()
        
        # Identify relevant topics
        relevant_topics = []
        for topic, keywords in self.topic_keywords.items():
            if any(keyword in query_lower for keyword in keywords):
                relevant_topics.append(topic)
        
        # Generate suggestions for each relevant topic
        for topic in relevant_topics:
            topic_keywords = self.topic_keywords[topic]
            
            # Find keywords not mentioned in query
            missing_keywords = [kw for kw in topic_keywords if kw not in query_lower]
            
            if missing_keywords:
                # Suggest exploring related aspects
                suggestion_text = f"Consider exploring: {', '.join(missing_keywords[:3])}"
                suggestions.append(QuerySuggestion(
                    suggestion=suggestion_text,
                    confidence=0.6,
                    reason=f"Related aspects in {topic.replace('_', ' ')} domain",
                    category='related'
                ))
        
        # Generate suggestions based on search results
        if search_results:
            # Extract frequently mentioned terms from results
            result_terms = self._extract_terms_from_results(search_results)
            
            for term, frequency in result_terms.most_common(3):
                if term not in query_lower and len(term) > 3:
                    suggestions.append(QuerySuggestion(
                        suggestion=f"Explore '{term}' which appears frequently in related content",
                        confidence=0.5 + min(frequency * 0.1, 0.3),
                        reason="Term frequently appears in search results",
                        category='related'
                    ))
        
        return suggestions
    
    def _generate_context_suggestions(self, 
                                    query: str, 
                                    previous_queries: List[str]) -> List[QuerySuggestion]:
        """Generate suggestions based on conversation context."""
        suggestions = []
        
        if not previous_queries:
            return suggestions
        
        # Analyze query progression
        query_words = set(query.lower().split())
        
        # Find common themes across queries
        all_words = []
        for prev_query in previous_queries[-3:]:  # Last 3 queries
            all_words.extend(prev_query.lower().split())
        
        word_freq = Counter(all_words)
        common_themes = [word for word, count in word_freq.most_common(5) 
                        if count > 1 and len(word) > 3]
        
        # Suggest exploring themes not in current query
        missing_themes = [theme for theme in common_themes if theme not in query_words]
        
        if missing_themes:
            suggestions.append(QuerySuggestion(
                suggestion=f"Consider connecting to previous topics: {', '.join(missing_themes[:2])}",
                confidence=0.7,
                reason="Building on conversation themes",
                category='related'
            ))
        
        # Suggest follow-up patterns
        if len(previous_queries) >= 2:
            suggestions.append(QuerySuggestion(
                suggestion="Ask about practical applications or real-world examples",
                confidence=0.6,
                reason="Natural progression in research conversations",
                category='expansion'
            ))
        
        return suggestions
    
    def _generate_result_based_suggestions(self, 
                                         query: str, 
                                         search_results: List[SearchResult]) -> List[QuerySuggestion]:
        """Generate suggestions based on search results quality."""
        suggestions = []
        
        if not search_results:
            suggestions.append(QuerySuggestion(
                suggestion="Try using more specific terms or synonyms",
                confidence=0.8,
                reason="No results found for current query",
                category='refinement'
            ))
            return suggestions
        
        # Analyze result quality
        avg_confidence = sum(r.similarity_score for r in search_results) / len(search_results)
        
        if avg_confidence < 0.3:
            suggestions.append(QuerySuggestion(
                suggestion="Try rephrasing with different terminology or more specific terms",
                confidence=0.8,
                reason="Low relevance scores in search results",
                category='refinement'
            ))
        
        # Check for result diversity
        doc_sources = set(r.chunk.document_id for r in search_results)
        if len(doc_sources) == 1:
            suggestions.append(QuerySuggestion(
                suggestion="Broaden your query to find information from multiple sources",
                confidence=0.7,
                reason="Results come from only one document",
                category='expansion'
            ))
        
        # Suggest drilling down if many results
        if len(search_results) > 8:
            suggestions.append(QuerySuggestion(
                suggestion="Add more specific criteria to narrow down the results",
                confidence=0.6,
                reason="Many results found - could be more specific",
                category='refinement'
            ))
        
        return suggestions
    
    def _generate_clarifying_questions(self, 
                                     query: str, 
                                     analysis: QueryAnalysis) -> List[str]:
        """Generate clarifying questions for ambiguous queries."""
        questions = []
        
        # Generic clarifying questions based on query type
        if analysis.query_type == 'comparison':
            questions.extend([
                "What specific aspects would you like to compare?",
                "Are you interested in technical, economic, or environmental comparisons?",
                "What is the context or use case for this comparison?"
            ])
        
        elif analysis.query_type == 'explanation':
            questions.extend([
                "What level of technical detail are you looking for?",
                "Are you interested in the basic principles or advanced mechanisms?",
                "Do you want historical context or current state information?"
            ])
        
        elif analysis.query_type == 'listing':
            questions.extend([
                "How many items would you like in the list?",
                "Should the list be prioritized or categorized?",
                "Are you looking for current or historical examples?"
            ])
        
        # Questions based on query ambiguity
        if analysis.complexity_score < 0.3:
            questions.append("Could you provide more context about what you're trying to learn?")
        
        # Questions for vague terms
        vague_terms = ['thing', 'stuff', 'it', 'this', 'that']
        if any(term in query.lower() for term in vague_terms):
            questions.append("Could you be more specific about what you're referring to?")
        
        return questions
    
    def _extract_related_topics(self, 
                              query: str, 
                              search_results: List[SearchResult] = None) -> List[str]:
        """Extract related topics from query and results."""
        topics = set()
        
        # Extract from query
        query_words = query.lower().split()
        
        # Add topic keywords that appear in query
        for topic, keywords in self.topic_keywords.items():
            if any(keyword in ' '.join(query_words) for keyword in keywords):
                # Add related keywords from this topic
                for keyword in keywords:
                    if keyword not in ' '.join(query_words):
                        topics.add(keyword)
        
        # Extract from search results
        if search_results:
            result_terms = self._extract_terms_from_results(search_results)
            
            # Add frequently mentioned terms
            for term, frequency in result_terms.most_common(10):
                if frequency > 1 and len(term) > 3 and term not in query.lower():
                    topics.add(term)
        
        return list(topics)
    
    def _extract_terms_from_results(self, search_results: List[SearchResult]) -> Counter:
        """Extract and count terms from search results."""
        terms = []
        
        for result in search_results:
            content = result.chunk.content.lower()
            
            # Extract meaningful terms (4+ characters, not common words)
            words = re.findall(r'\b[a-z]{4,}\b', content)
            
            # Filter out common words
            stop_words = {
                'that', 'this', 'with', 'from', 'they', 'have', 'been', 'were',
                'will', 'would', 'could', 'should', 'also', 'such', 'more',
                'most', 'some', 'many', 'much', 'very', 'well', 'good', 'best'
            }
            
            filtered_words = [word for word in words if word not in stop_words]
            terms.extend(filtered_words)
        
        return Counter(terms)
    
    def _calculate_improvement_score(self, 
                                   query: str, 
                                   suggestions: List[QuerySuggestion]) -> float:
        """Calculate how much the query could be improved."""
        # Base score from query analysis
        analysis = self.query_analyzer.analyze_query(query)
        base_score = 1.0 - analysis.complexity_score  # Lower complexity = more room for improvement
        
        # Adjust based on number and quality of suggestions
        suggestion_score = min(len(suggestions) * 0.1, 0.5)
        
        # Adjust based on suggestion confidence
        if suggestions:
            avg_confidence = sum(s.confidence for s in suggestions) / len(suggestions)
            confidence_bonus = avg_confidence * 0.3
        else:
            confidence_bonus = 0
        
        final_score = min(base_score + suggestion_score + confidence_bonus, 1.0)
        return final_score
    
    def generate_follow_up_suggestions(self, 
                                     query: str, 
                                     response: str) -> List[str]:
        """
        Generate follow-up question suggestions based on query and response.
        
        Args:
            query: Original query
            response: Generated response
            
        Returns:
            List of follow-up question suggestions
        """
        follow_ups = []
        
        # Extract key concepts from response
        response_words = response.lower().split()
        
        # Generate follow-ups based on query type
        analysis = self.query_analyzer.analyze_query(query)
        
        if analysis.query_type == 'simple_factual':
            follow_ups.extend([
                f"What are some examples of {self._extract_main_subject(query)}?",
                f"How is {self._extract_main_subject(query)} used in practice?",
                f"What are the latest developments in {self._extract_main_subject(query)}?"
            ])
        
        elif analysis.query_type == 'comparison':
            follow_ups.extend([
                "Which option would be better for specific use cases?",
                "What are the cost implications of each option?",
                "How do these compare in terms of environmental impact?"
            ])
        
        elif analysis.query_type == 'explanation':
            follow_ups.extend([
                "Can you provide a specific example?",
                "What are the main challenges or limitations?",
                "How has this evolved over time?"
            ])
        
        # Generate follow-ups based on response content
        if 'benefit' in response.lower() or 'advantage' in response.lower():
            follow_ups.append("What are the potential drawbacks or challenges?")
        
        if 'technology' in response.lower():
            follow_ups.append("What are the future prospects for this technology?")
        
        if 'research' in response.lower() or 'study' in response.lower():
            follow_ups.append("What are the current research directions in this area?")
        
        return follow_ups[:5]  # Limit to 5 suggestions
    
    def _extract_main_subject(self, query: str) -> str:
        """Extract the main subject from a query."""
        # Simple approach: find the main noun after question words
        words = query.lower().split()
        
        question_words = {'what', 'how', 'why', 'when', 'where', 'who', 'which'}
        
        for i, word in enumerate(words):
            if word in question_words and i + 1 < len(words):
                if words[i + 1] in ['is', 'are', 'does', 'do']:
                    # Return the subject after "what is", "how does", etc.
                    remaining_words = words[i + 2:]
                    return ' '.join(remaining_words).strip('?').strip()
        
        # Fallback: return the query without question words
        filtered_words = [w for w in words if w not in question_words]
        return ' '.join(filtered_words).strip('?').strip()
    
    def clear_cache(self):
        """Clear the suggestion cache."""
        self.suggestion_cache.clear()
        self.logger.info("Query refinement cache cleared")