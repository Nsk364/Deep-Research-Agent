"""
Text chunking functionality for document processing.

Implements intelligent text chunking that respects sentence and paragraph
boundaries while maintaining configurable chunk sizes and overlap.
"""

import re
import logging
from typing import List, Dict, Any
from dataclasses import dataclass

from .data_models import Document, TextChunk


@dataclass
class ChunkingConfig:
    """Configuration for text chunking parameters."""
    
    chunk_size: int = 512  # Target chunk size in characters
    overlap_size: int = 50  # Overlap between chunks in characters
    min_chunk_size: int = 100  # Minimum chunk size to avoid tiny chunks
    respect_sentences: bool = True  # Try to break at sentence boundaries
    respect_paragraphs: bool = True  # Try to break at paragraph boundaries


class TextChunker:
    """Handles intelligent text chunking for document processing."""
    
    def __init__(self, config: ChunkingConfig = None):
        self.config = config or ChunkingConfig()
        self.logger = logging.getLogger(__name__)
        
        # Sentence boundary patterns
        self.sentence_endings = re.compile(r'[.!?]+\s+')
        self.paragraph_breaks = re.compile(r'\n\s*\n')
    
    def chunk_text(self, document: Document) -> List[TextChunk]:
        """
        Split document into manageable chunks.
        
        Args:
            document: Document to chunk
            
        Returns:
            List of TextChunk objects
        """
        if not document.content.strip():
            self.logger.warning(f"Empty document content for {document.id}")
            return []
        
        # Clean and normalize text
        cleaned_text = self._clean_text(document.content)
        
        # Choose chunking strategy based on configuration
        if self.config.respect_paragraphs:
            chunks = self._chunk_by_paragraphs(cleaned_text, document)
        elif self.config.respect_sentences:
            chunks = self._chunk_by_sentences(cleaned_text, document)
        else:
            chunks = self._chunk_by_characters(cleaned_text, document)
        
        # Filter out chunks that are too small
        valid_chunks = [
            chunk for chunk in chunks 
            if len(chunk.content.strip()) >= self.config.min_chunk_size
        ]
        
        self.logger.info(f"Created {len(valid_chunks)} chunks for document {document.id}")
        return valid_chunks
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text content."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text)
        
        # Normalize line breaks
        text = re.sub(r'\r\n', '\n', text)
        text = re.sub(r'\r', '\n', text)
        
        # Remove excessive newlines but preserve paragraph breaks
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        return text.strip()
    
    def _chunk_by_paragraphs(self, text: str, document: Document) -> List[TextChunk]:
        """Chunk text by paragraph boundaries with size constraints."""
        paragraphs = self.paragraph_breaks.split(text)
        chunks = []
        current_chunk = ""
        chunk_index = 0
        
        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            if not paragraph:
                continue
                
            # If adding this paragraph would exceed chunk size, finalize current chunk
            if (current_chunk and 
                len(current_chunk) + len(paragraph) > self.config.chunk_size):
                
                chunk = self._create_chunk(
                    current_chunk, document, chunk_index
                )
                chunks.append(chunk)
                
                # Start new chunk with overlap from previous chunk
                current_chunk = self._get_overlap_text(current_chunk) + paragraph
                chunk_index += 1
            else:
                # Add paragraph to current chunk
                if current_chunk:
                    current_chunk += "\n\n" + paragraph
                else:
                    current_chunk = paragraph
        
        # Add final chunk if it has content
        if current_chunk.strip():
            chunk = self._create_chunk(current_chunk, document, chunk_index)
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_by_sentences(self, text: str, document: Document) -> List[TextChunk]:
        """Chunk text by sentence boundaries with size constraints."""
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = ""
        chunk_index = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # If adding this sentence would exceed chunk size, finalize current chunk
            if (current_chunk and 
                len(current_chunk) + len(sentence) > self.config.chunk_size):
                
                chunk = self._create_chunk(current_chunk, document, chunk_index)
                chunks.append(chunk)
                
                # Start new chunk with overlap
                current_chunk = self._get_overlap_text(current_chunk) + sentence
                chunk_index += 1
            else:
                # Add sentence to current chunk
                if current_chunk:
                    current_chunk += " " + sentence
                else:
                    current_chunk = sentence
        
        # Add final chunk if it has content
        if current_chunk.strip():
            chunk = self._create_chunk(current_chunk, document, chunk_index)
            chunks.append(chunk)
        
        return chunks
    
    def _chunk_by_characters(self, text: str, document: Document) -> List[TextChunk]:
        """Chunk text by character count with overlap."""
        chunks = []
        chunk_index = 0
        start = 0
        
        while start < len(text):
            # Calculate end position
            end = start + self.config.chunk_size
            
            # If this is not the last chunk, try to find a good break point
            if end < len(text):
                # Look for whitespace near the end to avoid breaking words
                for i in range(end, max(start + self.config.min_chunk_size, end - 50), -1):
                    if text[i].isspace():
                        end = i
                        break
            
            chunk_text = text[start:end].strip()
            
            if chunk_text:
                chunk = self._create_chunk(chunk_text, document, chunk_index)
                chunks.append(chunk)
                chunk_index += 1
            
            # Move start position with overlap
            start = end - self.config.overlap_size
            if start <= 0:
                start = end
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """Split text into sentences using regex patterns."""
        # Split on sentence endings
        sentences = self.sentence_endings.split(text)
        
        # Clean up sentences
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def _get_overlap_text(self, text: str) -> str:
        """Get overlap text from the end of current chunk."""
        if len(text) <= self.config.overlap_size:
            return text + " "
        
        overlap = text[-self.config.overlap_size:]
        
        # Try to start overlap at a word boundary
        space_index = overlap.find(' ')
        if space_index > 0:
            overlap = overlap[space_index + 1:]
        
        return overlap + " "
    
    def _create_chunk(self, content: str, document: Document, chunk_index: int) -> TextChunk:
        """Create a TextChunk object with proper metadata."""
        chunk_id = f"{document.id}_chunk_{chunk_index}"
        
        # Create metadata for the chunk
        chunk_metadata = {
            'source_document': document.id,
            'source_file': document.file_path,
            'chunk_length': len(content),
            'chunk_word_count': len(content.split()),
            **document.metadata  # Include document metadata
        }
        
        return TextChunk(
            id=chunk_id,
            content=content.strip(),
            document_id=document.id,
            chunk_index=chunk_index,
            metadata=chunk_metadata
        )
    
    def get_chunk_statistics(self, chunks: List[TextChunk]) -> Dict[str, Any]:
        """Get statistics about the chunking results."""
        if not chunks:
            return {}
        
        chunk_lengths = [len(chunk.content) for chunk in chunks]
        
        return {
            'total_chunks': len(chunks),
            'avg_chunk_length': sum(chunk_lengths) / len(chunk_lengths),
            'min_chunk_length': min(chunk_lengths),
            'max_chunk_length': max(chunk_lengths),
            'total_characters': sum(chunk_lengths)
        }