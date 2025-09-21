"""
PDF export functionality for research results.

This module provides professional PDF export capabilities with
proper formatting, headers, footers, and automatic page breaks.
"""

import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from datetime import datetime
import re

try:
    from reportlab.lib.pagesizes import letter, A4
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, PageBreak, 
        Table, TableStyle, KeepTogether
    )
    from reportlab.lib.enums import TA_LEFT, TA_CENTER, TA_RIGHT, TA_JUSTIFY
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

from .data_models import ResearchResult, SearchResult
from .conversation_manager import ConversationSession, ConversationTurn


class PDFExporter:
    """Exports research results and conversations to PDF format."""
    
    def __init__(self, export_path: str = "./exports"):
        """
        Initialize PDF exporter.
        
        Args:
            export_path: Directory to save exported files
        """
        if not REPORTLAB_AVAILABLE:
            raise ImportError(
                "reportlab is required for PDF export. Install with: "
                "pip install reportlab"
            )
        
        self.export_path = Path(export_path)
        self.export_path.mkdir(parents=True, exist_ok=True)
        
        self.logger = logging.getLogger(__name__)
        
        # Initialize styles
        self.styles = getSampleStyleSheet()
        self._setup_custom_styles()
    
    def _setup_custom_styles(self):
        """Set up custom paragraph styles."""
        # Title style
        self.styles.add(ParagraphStyle(
            name='CustomTitle',
            parent=self.styles['Title'],
            fontSize=24,
            spaceAfter=30,
            textColor=colors.darkblue,
            alignment=TA_CENTER
        ))
        
        # Subtitle style
        self.styles.add(ParagraphStyle(
            name='CustomSubtitle',
            parent=self.styles['Heading1'],
            fontSize=16,
            spaceAfter=20,
            textColor=colors.darkblue,
            alignment=TA_LEFT
        ))
        
        # Query style
        self.styles.add(ParagraphStyle(
            name='QueryStyle',
            parent=self.styles['Normal'],
            fontSize=14,
            spaceAfter=15,
            leftIndent=20,
            rightIndent=20,
            backColor=colors.lightgrey,
            borderColor=colors.grey,
            borderWidth=1,
            borderPadding=10
        ))
        
        # Response style
        self.styles.add(ParagraphStyle(
            name='ResponseStyle',
            parent=self.styles['Normal'],
            fontSize=12,
            spaceAfter=15,
            alignment=TA_JUSTIFY,
            leftIndent=10,
            rightIndent=10
        ))
        
        # Source style
        self.styles.add(ParagraphStyle(
            name='SourceStyle',
            parent=self.styles['Normal'],
            fontSize=10,
            spaceAfter=10,
            leftIndent=20,
            textColor=colors.darkgrey
        ))
        
        # Footer style
        self.styles.add(ParagraphStyle(
            name='FooterStyle',
            parent=self.styles['Normal'],
            fontSize=8,
            textColor=colors.grey,
            alignment=TA_CENTER
        ))
    
    def export_research_result(self, 
                             result: ResearchResult,
                             filename: str = None,
                             include_sources: bool = True,
                             include_reasoning: bool = True) -> str:
        """
        Export a research result to PDF.
        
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
            filename = f"research_{safe_query[:30]}_{timestamp}.pdf"
        
        if not filename.endswith('.pdf'):
            filename += '.pdf'
        
        filepath = self.export_path / filename
        
        try:
            # Create PDF document
            doc = SimpleDocTemplate(
                str(filepath),
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=72
            )
            
            # Build content
            story = []
            
            # Add header
            story.extend(self._build_header(result))
            
            # Add main content
            story.extend(self._build_query_section(result))
            story.extend(self._build_response_section(result))
            
            if include_reasoning and result.reasoning_steps:
                story.extend(self._build_reasoning_section(result))
            
            if include_sources and result.sources:
                story.extend(self._build_sources_section(result))
            
            # Add footer info
            story.extend(self._build_footer())
            
            # Build PDF
            doc.build(story)
            
            self.logger.info(f"Exported research result to PDF: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to export research result to PDF: {e}")
            raise
    
    def export_conversation_session(self, 
                                  session: ConversationSession,
                                  filename: str = None,
                                  include_metadata: bool = True) -> str:
        """
        Export a conversation session to PDF.
        
        Args:
            session: Conversation session to export
            filename: Custom filename (auto-generated if None)
            include_metadata: Whether to include session metadata
            
        Returns:
            Path to exported file
        """
        if not filename:
            timestamp = session.created_at.strftime("%Y%m%d_%H%M%S")
            filename = f"conversation_{session.session_id}_{timestamp}.pdf"
        
        if not filename.endswith('.pdf'):
            filename += '.pdf'
        
        filepath = self.export_path / filename
        
        try:
            # Create PDF document
            doc = SimpleDocTemplate(
                str(filepath),
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=72
            )
            
            # Build content
            story = []
            
            # Add header
            story.extend(self._build_conversation_header(session))
            
            # Add session metadata
            if include_metadata:
                story.extend(self._build_session_metadata(session))
            
            # Add conversation turns
            story.extend(self._build_conversation_content(session))
            
            # Add footer
            story.extend(self._build_footer())
            
            # Build PDF
            doc.build(story)
            
            self.logger.info(f"Exported conversation session to PDF: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to export conversation session to PDF: {e}")
            raise
    
    def export_multiple_results(self, 
                              results: List[ResearchResult],
                              title: str = "Research Report",
                              filename: str = None) -> str:
        """
        Export multiple research results as a comprehensive PDF report.
        
        Args:
            results: List of research results
            title: Report title
            filename: Custom filename (auto-generated if None)
            
        Returns:
            Path to exported file
        """
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"research_report_{timestamp}.pdf"
        
        if not filename.endswith('.pdf'):
            filename += '.pdf'
        
        filepath = self.export_path / filename
        
        try:
            # Create PDF document
            doc = SimpleDocTemplate(
                str(filepath),
                pagesize=A4,
                rightMargin=72,
                leftMargin=72,
                topMargin=72,
                bottomMargin=72
            )
            
            # Build content
            story = []
            
            # Add report header
            story.extend(self._build_report_header(title, results))
            
            # Add executive summary
            story.extend(self._build_executive_summary(results))
            
            # Add table of contents
            story.extend(self._build_table_of_contents(results))
            
            # Add page break before main content
            story.append(PageBreak())
            
            # Add individual results
            for i, result in enumerate(results, 1):
                story.extend(self._build_numbered_result(result, i))
                if i < len(results):  # Don't add page break after last result
                    story.append(PageBreak())
            
            # Add consolidated sources
            story.append(PageBreak())
            story.extend(self._build_consolidated_sources(results))
            
            # Add footer
            story.extend(self._build_footer())
            
            # Build PDF
            doc.build(story)
            
            self.logger.info(f"Exported research report to PDF: {filepath}")
            return str(filepath)
            
        except Exception as e:
            self.logger.error(f"Failed to export research report to PDF: {e}")
            raise
    
    def _build_header(self, result: ResearchResult) -> List:
        """Build PDF header for research result."""
        elements = []
        
        # Title
        elements.append(Paragraph("Research Result", self.styles['CustomTitle']))
        elements.append(Spacer(1, 20))
        
        # Metadata table
        metadata = [
            ['Query:', result.query],
            ['Generated:', datetime.now().strftime("%Y-%m-%d %H:%M:%S")],
            ['Confidence:', f"{result.confidence_score:.2f}"],
            ['Sources:', str(len(result.sources))]
        ]
        
        table = Table(metadata, colWidths=[1.5*inch, 4.5*inch])
        table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 30))
        
        return elements
    
    def _build_conversation_header(self, session: ConversationSession) -> List:
        """Build PDF header for conversation session."""
        elements = []
        
        # Title
        elements.append(Paragraph("Conversation Session", self.styles['CustomTitle']))
        elements.append(Spacer(1, 20))
        
        # Session info
        metadata = [
            ['Session ID:', session.session_id],
            ['Created:', session.created_at.strftime("%Y-%m-%d %H:%M:%S")],
            ['Last Activity:', session.last_activity.strftime("%Y-%m-%d %H:%M:%S")],
            ['Total Turns:', str(len(session.turns))]
        ]
        
        table = Table(metadata, colWidths=[1.5*inch, 4.5*inch])
        table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 30))
        
        return elements
    
    def _build_report_header(self, title: str, results: List[ResearchResult]) -> List:
        """Build PDF header for research report."""
        elements = []
        
        # Title
        elements.append(Paragraph(title, self.styles['CustomTitle']))
        elements.append(Spacer(1, 20))
        
        # Report metadata
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        avg_confidence = sum(r.confidence_score for r in results) / len(results)
        
        metadata = [
            ['Generated:', timestamp],
            ['Total Queries:', str(len(results))],
            ['Average Confidence:', f"{avg_confidence:.2f}"],
            ['Total Sources:', str(sum(len(r.sources) for r in results))]
        ]
        
        table = Table(metadata, colWidths=[1.5*inch, 4.5*inch])
        table.setStyle(TableStyle([
            ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
            ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, -1), 10),
            ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 30))
        
        return elements
    
    def _build_query_section(self, result: ResearchResult) -> List:
        """Build query section."""
        elements = []
        
        elements.append(Paragraph("Query", self.styles['CustomSubtitle']))
        elements.append(Paragraph(result.query, self.styles['QueryStyle']))
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_response_section(self, result: ResearchResult) -> List:
        """Build response section."""
        elements = []
        
        elements.append(Paragraph("Response", self.styles['CustomSubtitle']))
        
        # Format response text
        formatted_response = self._format_text_for_pdf(result.response)
        elements.append(Paragraph(formatted_response, self.styles['ResponseStyle']))
        
        # Add confidence indicator
        confidence_text = f"<b>Confidence Score:</b> {result.confidence_score:.2f} / 1.00"
        elements.append(Paragraph(confidence_text, self.styles['Normal']))
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_reasoning_section(self, result: ResearchResult) -> List:
        """Build reasoning process section."""
        elements = []
        
        elements.append(Paragraph("Reasoning Process", self.styles['CustomSubtitle']))
        
        for i, step in enumerate(result.reasoning_steps, 1):
            step_text = f"{i}. {step}"
            elements.append(Paragraph(step_text, self.styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_sources_section(self, result: ResearchResult) -> List:
        """Build sources section."""
        elements = []
        
        elements.append(Paragraph("Sources", self.styles['CustomSubtitle']))
        
        # Group sources by document
        sources_by_doc = {}
        for source in result.sources:
            doc_name = source.document_metadata.get('filename', 'Unknown Document')
            if doc_name not in sources_by_doc:
                sources_by_doc[doc_name] = []
            sources_by_doc[doc_name].append(source)
        
        # Build sources content
        for doc_name, sources in sources_by_doc.items():
            # Document header
            elements.append(Paragraph(f"<b>{doc_name}</b>", self.styles['Heading2']))
            
            for i, source in enumerate(sources, 1):
                # Source header
                relevance_text = f"Excerpt {i} (Relevance: {source.similarity_score:.3f})"
                elements.append(Paragraph(relevance_text, self.styles['Normal']))
                
                # Source content
                content_preview = source.chunk.content[:300]
                if len(source.chunk.content) > 300:
                    content_preview += "..."
                
                formatted_content = self._format_text_for_pdf(content_preview)
                elements.append(Paragraph(formatted_content, self.styles['SourceStyle']))
                elements.append(Spacer(1, 10))
        
        return elements
    
    def _build_session_metadata(self, session: ConversationSession) -> List:
        """Build session metadata section."""
        elements = []
        
        elements.append(Paragraph("Session Overview", self.styles['CustomSubtitle']))
        
        duration = session.last_activity - session.created_at
        duration_minutes = duration.total_seconds() / 60
        
        metadata_items = [
            f"Duration: {duration_minutes:.1f} minutes",
            f"Total Interactions: {len(session.turns)}"
        ]
        
        if session.turns:
            avg_confidence = sum(turn.confidence_score for turn in session.turns) / len(session.turns)
            metadata_items.append(f"Average Confidence: {avg_confidence:.2f}")
            
            total_sources = sum(turn.sources_count for turn in session.turns)
            metadata_items.append(f"Total Sources Used: {total_sources}")
        
        for item in metadata_items:
            elements.append(Paragraph(f"• {item}", self.styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_conversation_content(self, session: ConversationSession) -> List:
        """Build conversation content section."""
        elements = []
        
        elements.append(Paragraph("Conversation", self.styles['CustomSubtitle']))
        
        for i, turn in enumerate(session.turns, 1):
            # Turn header
            timestamp = turn.timestamp.strftime("%H:%M:%S")
            turn_header = f"Turn {i} [{timestamp}]"
            elements.append(Paragraph(turn_header, self.styles['Heading2']))
            
            # Query
            elements.append(Paragraph(f"<b>Q:</b> {turn.query}", self.styles['Normal']))
            elements.append(Spacer(1, 5))
            
            # Response
            formatted_response = self._format_text_for_pdf(turn.response)
            elements.append(Paragraph(f"<b>A:</b> {formatted_response}", self.styles['ResponseStyle']))
            
            # Metadata
            metadata_text = f"<i>Confidence: {turn.confidence_score:.2f} | Sources: {turn.sources_count}</i>"
            elements.append(Paragraph(metadata_text, self.styles['Normal']))
            
            elements.append(Spacer(1, 15))
        
        return elements
    
    def _build_executive_summary(self, results: List[ResearchResult]) -> List:
        """Build executive summary section."""
        elements = []
        
        elements.append(Paragraph("Executive Summary", self.styles['CustomSubtitle']))
        
        # Calculate statistics
        total_queries = len(results)
        avg_confidence = sum(r.confidence_score for r in results) / total_queries
        total_sources = sum(len(r.sources) for r in results)
        
        summary_text = f"This report contains {total_queries} research queries with an average confidence score of {avg_confidence:.2f}. "
        summary_text += f"A total of {total_sources} source documents were referenced across all queries."
        
        elements.append(Paragraph(summary_text, self.styles['ResponseStyle']))
        
        # High-confidence results
        high_confidence_results = [r for r in results if r.confidence_score > 0.7]
        if high_confidence_results:
            confidence_text = f"High-Confidence Results: {len(high_confidence_results)} out of {total_queries} queries achieved confidence scores above 0.7."
            elements.append(Paragraph(confidence_text, self.styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_table_of_contents(self, results: List[ResearchResult]) -> List:
        """Build table of contents."""
        elements = []
        
        elements.append(Paragraph("Table of Contents", self.styles['CustomSubtitle']))
        
        for i, result in enumerate(results, 1):
            # Truncate long queries for TOC
            query_text = result.query
            if len(query_text) > 60:
                query_text = query_text[:60] + "..."
            
            toc_entry = f"{i}. {query_text}"
            elements.append(Paragraph(toc_entry, self.styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_numbered_result(self, result: ResearchResult, number: int) -> List:
        """Build a numbered result section."""
        elements = []
        
        # Section header
        header_text = f"{number}. {result.query}"
        elements.append(Paragraph(header_text, self.styles['CustomSubtitle']))
        
        # Confidence
        confidence_text = f"<b>Confidence:</b> {result.confidence_score:.2f}"
        elements.append(Paragraph(confidence_text, self.styles['Normal']))
        elements.append(Spacer(1, 10))
        
        # Response
        formatted_response = self._format_text_for_pdf(result.response)
        elements.append(Paragraph(formatted_response, self.styles['ResponseStyle']))
        
        # Sources summary
        if result.sources:
            sources_text = f"<b>Sources:</b> {len(result.sources)} documents referenced"
            elements.append(Paragraph(sources_text, self.styles['Normal']))
        
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_consolidated_sources(self, results: List[ResearchResult]) -> List:
        """Build consolidated sources section."""
        elements = []
        
        elements.append(Paragraph("Consolidated Sources", self.styles['CustomSubtitle']))
        
        # Collect all unique sources
        all_sources = {}
        for result in results:
            for source in result.sources:
                doc_name = source.document_metadata.get('filename', 'Unknown')
                if doc_name not in all_sources:
                    all_sources[doc_name] = {
                        'document': source.document_metadata,
                        'usage_count': 0,
                        'relevance_scores': []
                    }
                
                all_sources[doc_name]['usage_count'] += 1
                all_sources[doc_name]['relevance_scores'].append(source.similarity_score)
        
        # Create sources table
        table_data = [['Document', 'Usage Count', 'Avg. Relevance', 'File Size']]
        
        # Sort by usage count
        sorted_sources = sorted(all_sources.items(), key=lambda x: x[1]['usage_count'], reverse=True)
        
        for doc_name, info in sorted_sources:
            usage_count = info['usage_count']
            avg_relevance = sum(info['relevance_scores']) / len(info['relevance_scores'])
            file_size = info['document'].get('file_size', 'Unknown')
            
            table_data.append([doc_name, str(usage_count), f"{avg_relevance:.3f}", str(file_size)])
        
        table = Table(table_data, colWidths=[2.5*inch, 1*inch, 1*inch, 1*inch])
        table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.grey),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 10),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 12),
            ('BACKGROUND', (0, 1), (-1, -1), colors.beige),
            ('FONTSIZE', (0, 1), (-1, -1), 9),
            ('GRID', (0, 0), (-1, -1), 1, colors.black)
        ]))
        
        elements.append(table)
        elements.append(Spacer(1, 20))
        
        return elements
    
    def _build_footer(self) -> List:
        """Build PDF footer."""
        elements = []
        
        elements.append(Spacer(1, 30))
        footer_text = f"Generated by Deep Researcher Agent on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        elements.append(Paragraph(footer_text, self.styles['FooterStyle']))
        
        return elements
    
    def _format_text_for_pdf(self, text: str) -> str:
        """Format text for PDF rendering."""
        # Escape HTML characters
        text = text.replace('&', '&amp;')
        text = text.replace('<', '&lt;')
        text = text.replace('>', '&gt;')
        
        # Handle line breaks
        text = text.replace('\n\n', '<br/><br/>')
        text = text.replace('\n', '<br/>')
        
        return text
    
    def get_export_stats(self) -> Dict[str, Any]:
        """Get export statistics."""
        export_files = list(self.export_path.glob("*.pdf"))
        
        return {
            'export_directory': str(self.export_path),
            'total_exports': len(export_files),
            'recent_exports': [f.name for f in sorted(export_files, key=lambda x: x.stat().st_mtime, reverse=True)[:5]]
        }