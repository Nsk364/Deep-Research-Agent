"""
Markdown export functionality for research results.

This module provides structured Markdown export capabilities with
proper formatting, citations, and table of contents generation.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import re

from .data_models import ResearchResult, SearchResult
from .conversation_manager import ConversationSession, ConversationTurn


class MarkdownExporter:
    """Exports research results and conversations to Markdown format."""
    
    def __init__(self, export_path: str = "./exports"):
        """
        Initialize Markdown exporter.
        
        Args:
            export_path: Directory to save exported files
        """
        self.export_path = Path(export_path)
        self.export_path.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
    
    def export_research_result(self, 
                             result: ResearchResult,
                             filename: str = None,
                             include_sources: bool = True,
                             include_reasoning: bool = True) -> str:
        """
        Export a research result to Markdown.
        
        Args:
            result: Research result to export
            filename: Custom filename (auto-generated if None)
            include_sources: Whether to include source details
            include_reasoning: Whether to include reasoning steps
            
        Returns:
            Path to exported file
        """
        if not filename:
            # Generate filename from query
            safe_query = re.sub(r'[^\w\s-]', '', result.query)
            safe_query = re.sub(r'[-\s]+', '-', safe_query)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"research_{safe_query[:30]}_{timestamp}.md"
        
        if not filename.endswith('.md'):
            filename += '.md'
        
        filepath = self.export_path / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                # Write header
                f.write(self._generate_header(result))
                
                # Write table of contents
                f.write(self._generate_toc(include_sources, include_reasoning))
                
                # Write main content
                f.write(self._generate_query_section(result))
                f.write(self._generate_response_section(result))
                
                if include_reasoning and result.reasoning_steps:
                    f.write(self._generate_reasoning_section(result))
                
                if include_sources and result.sources:
                    f.write(self._generate_sources_section(result))
                
                # Write footer
                f.write(self._generate_footer())
            
            self.logger.info(f"Exported research result to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to export research result: {e}")
            raise
    
    def export_conversation_session(self, 
                                  session: ConversationSession,
                                  filename: str = None,
                                  include_metadata: bool = True) -> str:
        """
        Export a conversation session to Markdown.
        
        Args:
            session: Conversation session to export
            filename: Custom filename (auto-generated if None)
            include_metadata: Whether to include session metadata
            
        Returns:
            Path to exported file
        """
        if not filename:
            timestamp = session.created_at.strftime("%Y%m%d_%H%M%S")
            filename = f"conversation_{session.session_id}_{timestamp}.md"
        
        if not filename.endswith('.md'):
            filename += '.md'
        
        filepath = self.export_path / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                # Write header
                f.write(self._generate_conversation_header(session))
                
                # Write session metadata
                if include_metadata:
                    f.write(self._generate_session_metadata(session))
                
                # Write conversation turns
                f.write(self._generate_conversation_content(session))
                
                # Write footer
                f.write(self._generate_footer())
            
            self.logger.info(f"Exported conversation session to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to export conversation session: {e}")
            raise
    
    def export_multiple_results(self, 
                              results: List[ResearchResult],
                              title: str = "Research Report",
                              filename: str = None) -> str:
        """
        Export multiple research results as a comprehensive report.
        
        Args:
            results: List of research results
            title: Report title
            filename: Custom filename (auto-generated if None)
            
        Returns:
            Path to exported file
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"research_report_{timestamp}.md"
        
        if not filename.endswith('.md'):
            filename += '.md'
        
        filepath = self.export_path / filename
        
        try:
            with open(filepath, 'w', encoding='utf-8') as f:
                # Write report header
                f.write(self._generate_report_header(title, results))
                
                # Write executive summary
                f.write(self._generate_executive_summary(results))
                
                # Write individual results
                for i, result in enumerate(results, 1):
                    f.write(f"\n## {i}. {result.query}\n\n")
                    f.write(f"**Confidence:** {result.confidence_score:.2f}\n\n")
                    f.write(f"{result.response}\n\n")
                    
                    if result.sources:
                        f.write(f"**Sources:** {len(result.sources)} documents\n\n")
                
                # Write consolidated sources
                f.write(self._generate_consolidated_sources(results))
                
                # Write footer
                f.write(self._generate_footer())
            
            self.logger.info(f"Exported research report to: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to export research report: {e}")
            raise
    
    def _generate_header(self, result: ResearchResult) -> str:
        """Generate Markdown header for research result."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return f"""# Research Result

**Query:** {result.query}  
**Generated:** {timestamp}  
**Confidence:** {result.confidence_score:.2f}  
**Sources:** {len(result.sources)}

---

"""
    
    def _generate_conversation_header(self, session: ConversationSession) -> str:
        """Generate Markdown header for conversation session."""
        return f"""# Conversation Session

**Session ID:** {session.session_id}  
**Created:** {session.created_at.strftime("%Y-%m-%d %H:%M:%S")}  
**Last Activity:** {session.last_activity.strftime("%Y-%m-%d %H:%M:%S")}  
**Total Turns:** {len(session.turns)}

---

"""
    
    def _generate_report_header(self, title: str, results: List[ResearchResult]) -> str:
        """Generate Markdown header for research report."""
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        return f"""# {title}

**Generated:** {timestamp}  
**Total Queries:** {len(results)}  
**Average Confidence:** {sum(r.confidence_score for r in results) / len(results):.2f}

---

"""
    
    def _generate_toc(self, include_sources: bool, include_reasoning: bool) -> str:
        """Generate table of contents."""
        toc = """## Table of Contents

1. [Query](#query)
2. [Response](#response)
"""
        
        if include_reasoning:
            toc += "3. [Reasoning Process](#reasoning-process)\n"
        
        if include_sources:
            toc += f"{'4' if include_reasoning else '3'}. [Sources](#sources)\n"
        
        return toc + "\n---\n\n"
    
    def _generate_query_section(self, result: ResearchResult) -> str:
        """Generate query section."""
        return f"""## Query

> {result.query}

"""
    
    def _generate_response_section(self, result: ResearchResult) -> str:
        """Generate response section."""
        # Format response with proper paragraphs
        formatted_response = self._format_response_text(result.response)
        
        return f"""## Response

{formatted_response}

**Confidence Score:** {result.confidence_score:.2f} / 1.00

"""
    
    def _generate_reasoning_section(self, result: ResearchResult) -> str:
        """Generate reasoning process section."""
        section = "## Reasoning Process\n\n"
        
        for i, step in enumerate(result.reasoning_steps, 1):
            section += f"{i}. {step}\n"
        
        return section + "\n"
    
    def _generate_sources_section(self, result: ResearchResult) -> str:
        """Generate sources section."""
        section = "## Sources\n\n"
        
        # Group sources by document
        sources_by_doc = {}
        for source in result.sources:
            doc_name = source.document_metadata.get('filename', 'Unknown Document')
            if doc_name not in sources_by_doc:
                sources_by_doc[doc_name] = []
            sources_by_doc[doc_name].append(source)
        
        # Write sources by document
        for doc_name, sources in sources_by_doc.items():
            section += f"### {doc_name}\n\n"
            
            for i, source in enumerate(sources, 1):
                section += f"**Excerpt {i}** (Relevance: {source.similarity_score:.3f})\n\n"
                
                # Format source content
                content_preview = source.chunk.content[:300]
                if len(source.chunk.content) > 300:
                    content_preview += "..."
                
                section += f"> {content_preview}\n\n"
        
        return section
    
    def _generate_session_metadata(self, session: ConversationSession) -> str:
        """Generate session metadata section."""
        duration = session.last_activity - session.created_at
        duration_minutes = duration.total_seconds() / 60
        
        section = "## Session Overview\n\n"
        section += f"- **Duration:** {duration_minutes:.1f} minutes\n"
        section += f"- **Total Interactions:** {len(session.turns)}\n"
        
        if session.turns:
            avg_confidence = sum(turn.confidence_score for turn in session.turns) / len(session.turns)
            section += f"- **Average Confidence:** {avg_confidence:.2f}\n"
            
            total_sources = sum(turn.sources_count for turn in session.turns)
            section += f"- **Total Sources Used:** {total_sources}\n"
        
        if session.metadata:
            section += f"- **Metadata:** {session.metadata}\n"
        
        return section + "\n---\n\n"
    
    def _generate_conversation_content(self, session: ConversationSession) -> str:
        """Generate conversation content section."""
        section = "## Conversation\n\n"
        
        for i, turn in enumerate(session.turns, 1):
            timestamp = turn.timestamp.strftime("%H:%M:%S")
            
            section += f"### Turn {i} [{timestamp}]\n\n"
            section += f"**Q:** {turn.query}\n\n"
            
            # Format response
            formatted_response = self._format_response_text(turn.response)
            section += f"**A:** {formatted_response}\n\n"
            
            section += f"*Confidence: {turn.confidence_score:.2f} | Sources: {turn.sources_count}*\n\n"
            
            # Add reasoning steps if available
            if turn.reasoning_steps:
                section += "**Reasoning:**\n"
                for step in turn.reasoning_steps[-2:]:  # Show last 2 steps
                    section += f"- {step}\n"
                section += "\n"
            
            section += "---\n\n"
        
        return section
    
    def _generate_executive_summary(self, results: List[ResearchResult]) -> str:
        """Generate executive summary for multiple results."""
        section = "## Executive Summary\n\n"
        
        # Calculate statistics
        total_queries = len(results)
        avg_confidence = sum(r.confidence_score for r in results) / total_queries
        total_sources = sum(len(r.sources) for r in results)
        
        section += f"This report contains {total_queries} research queries with an average confidence score of {avg_confidence:.2f}. "
        section += f"A total of {total_sources} source documents were referenced across all queries.\n\n"
        
        # Identify key themes
        all_queries = [r.query for r in results]
        key_themes = self._extract_key_themes(all_queries)
        
        if key_themes:
            section += f"**Key Research Themes:** {', '.join(key_themes)}\n\n"
        
        # Highlight high-confidence results
        high_confidence_results = [r for r in results if r.confidence_score > 0.7]
        if high_confidence_results:
            section += f"**High-Confidence Results:** {len(high_confidence_results)} out of {total_queries} queries\n\n"
        
        return section + "---\n\n"
    
    def _generate_consolidated_sources(self, results: List[ResearchResult]) -> str:
        """Generate consolidated sources section."""
        section = "## Consolidated Sources\n\n"
        
        # Collect all unique sources
        all_sources = {}
        for result in results:
            for source in result.sources:
                doc_name = source.document_metadata.get('filename', 'Unknown')
                if doc_name not in all_sources:
                    all_sources[doc_name] = {
                        'document': source.document_metadata,
                        'usage_count': 0,
                        'avg_relevance': 0,
                        'relevance_scores': []
                    }
                
                all_sources[doc_name]['usage_count'] += 1
                all_sources[doc_name]['relevance_scores'].append(source.similarity_score)
        
        # Calculate average relevance
        for doc_name, info in all_sources.items():
            info['avg_relevance'] = sum(info['relevance_scores']) / len(info['relevance_scores'])
        
        # Sort by usage count
        sorted_sources = sorted(all_sources.items(), key=lambda x: x[1]['usage_count'], reverse=True)
        
        section += "| Document | Usage Count | Avg. Relevance | File Size |\n"
        section += "|----------|-------------|----------------|----------|\n"
        
        for doc_name, info in sorted_sources:
            usage_count = info['usage_count']
            avg_relevance = info['avg_relevance']
            file_size = info['document'].get('file_size', 'Unknown')
            
            section += f"| {doc_name} | {usage_count} | {avg_relevance:.3f} | {file_size} |\n"
        
        return section + "\n"
    
    def _generate_footer(self) -> str:
        """Generate Markdown footer."""
        return f"""
---

*Generated by Deep Researcher Agent on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}*
"""
    
    def _format_response_text(self, text: str) -> str:
        """Format response text for better Markdown presentation."""
        # Split into paragraphs
        paragraphs = text.split('\n\n')
        
        formatted_paragraphs = []
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if paragraph:
                # Handle lists
                if paragraph.startswith(('1.', '2.', '3.', '•', '-')):
                    # It's already a list, keep as is
                    formatted_paragraphs.append(paragraph)
                else:
                    # Regular paragraph
                    formatted_paragraphs.append(paragraph)
        
        return '\n\n'.join(formatted_paragraphs)
    
    def _extract_key_themes(self, queries: List[str]) -> List[str]:
        """Extract key themes from a list of queries."""
        # Simple keyword extraction
        all_words = []
        for query in queries:
            words = re.findall(r'\b[a-zA-Z]{4,}\b', query.lower())
            all_words.extend(words)
        
        # Count word frequency
        from collections import Counter
        word_freq = Counter(all_words)
        
        # Filter out common words
        stop_words = {
            'what', 'how', 'why', 'when', 'where', 'who', 'which', 'that',
            'this', 'with', 'from', 'they', 'have', 'been', 'were', 'will',
            'would', 'could', 'should', 'also', 'such', 'more', 'most'
        }
        
        themes = []
        for word, count in word_freq.most_common(10):
            if word not in stop_words and count > 1:
                themes.append(word)
        
        return themes[:5]  # Return top 5 themes
    
    def get_export_stats(self) -> Dict[str, Any]:
        """Get export statistics."""
        export_files = list(self.export_path.glob("*.md"))
        
        return {
            'export_directory': str(self.export_path),
            'total_exports': len(export_files),
            'recent_exports': [f.name for f in sorted(export_files, key=lambda x: x.stat().st_mtime, reverse=True)[:5]]
        }