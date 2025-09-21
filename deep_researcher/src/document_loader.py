"""
Document loader for multiple file formats.

Supports loading and processing of .txt, .pdf, and .md files
with error handling and metadata extraction.
"""

import os
import logging
from pathlib import Path
from typing import List, Dict, Any
from datetime import datetime
import hashlib

try:
    import PyPDF2
    import fitz  # PyMuPDF for better PDF text extraction
    PDF_ADVANCED = True
except ImportError:
    try:
        import PyPDF2
        fitz = None
        PDF_ADVANCED = False
    except ImportError:
        PyPDF2 = None
        fitz = None
        PDF_ADVANCED = False

try:
    import docx
except ImportError:
    docx = None

from .data_models import Document


class DocumentLoader:
    """Handles loading documents from various file formats."""
    
    SUPPORTED_FORMATS = {'.txt', '.md', '.pdf', '.docx'}
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        
    def load_documents(self, data_path: str) -> List[Document]:
        """
        Load all supported documents from the specified directory.
        
        Args:
            data_path: Path to directory containing documents
            
        Returns:
            List of Document objects
        """
        documents = []
        data_dir = Path(data_path)
        
        if not data_dir.exists():
            self.logger.error(f"Data directory does not exist: {data_path}")
            return documents
            
        self.logger.info(f"Loading documents from: {data_path}")
        
        for file_path in data_dir.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.SUPPORTED_FORMATS:
                try:
                    document = self._load_single_document(file_path)
                    if document:
                        documents.append(document)
                        self.logger.info(f"Loaded: {file_path.name}")
                except Exception as e:
                    self.logger.error(f"Failed to load {file_path}: {str(e)}")
                    
        self.logger.info(f"Successfully loaded {len(documents)} documents")
        return documents
    
    def _load_single_document(self, file_path: Path) -> Document:
        """
        Load a single document file.
        
        Args:
            file_path: Path to the document file
            
        Returns:
            Document object or None if loading fails
        """
        file_extension = file_path.suffix.lower()
        
        # Generate unique document ID based on file path and content hash
        doc_id = self._generate_document_id(file_path)
        
        # Extract metadata
        metadata = self._extract_metadata(file_path)
        
        # Load content based on file type
        if file_extension == '.txt':
            content = self._load_text_file(file_path)
        elif file_extension == '.md':
            content = self._load_markdown_file(file_path)
        elif file_extension == '.pdf':
            content = self._load_pdf_file(file_path)
        elif file_extension == '.docx':
            content = self._load_docx_file(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_extension}")
            
        if not content or not content.strip():
            self.logger.warning(f"Empty content in file: {file_path}")
            return None
            
        return Document(
            id=doc_id,
            content=content,
            metadata=metadata,
            file_path=str(file_path),
            created_at=datetime.now()
        )
    
    def _load_text_file(self, file_path: Path) -> str:
        """Load content from a text file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                return f.read()
        except UnicodeDecodeError:
            # Try with different encoding
            with open(file_path, 'r', encoding='latin-1') as f:
                return f.read()
    
    def _load_markdown_file(self, file_path: Path) -> str:
        """Load content from a markdown file."""
        return self._load_text_file(file_path)  # Markdown is text-based
    
    def _load_pdf_file(self, file_path: Path) -> str:
        """Load content from a PDF file using the best available method."""
        if PyPDF2 is None:
            raise ImportError("PyPDF2 is required for PDF support. Install with: pip install PyPDF2")
        
        # Try PyMuPDF first for better text extraction
        if fitz is not None:
            return self._load_pdf_with_pymupdf(file_path)
        else:
            return self._load_pdf_with_pypdf2(file_path)
    
    def _load_pdf_with_pymupdf(self, file_path: Path) -> str:
        """Load PDF content using PyMuPDF (fitz) for better text extraction."""
        content = []
        try:
            doc = fitz.open(str(file_path))
            
            for page_num in range(len(doc)):
                try:
                    page = doc.load_page(page_num)
                    text = page.get_text()
                    
                    # Clean up the extracted text
                    if text.strip():
                        # Remove excessive whitespace and normalize line breaks
                        cleaned_text = self._clean_pdf_text(text)
                        if cleaned_text:
                            content.append(cleaned_text)
                            
                except Exception as e:
                    self.logger.warning(f"Failed to extract text from page {page_num} in {file_path}: {e}")
            
            doc.close()
            
        except Exception as e:
            self.logger.error(f"Failed to read PDF with PyMuPDF {file_path}: {e}")
            # Fallback to PyPDF2
            return self._load_pdf_with_pypdf2(file_path)
            
        return '\n\n'.join(content)
    
    def _load_pdf_with_pypdf2(self, file_path: Path) -> str:
        """Load PDF content using PyPDF2 as fallback."""
        content = []
        try:
            with open(file_path, 'rb') as f:
                pdf_reader = PyPDF2.PdfReader(f)
                
                for page_num, page in enumerate(pdf_reader.pages):
                    try:
                        text = page.extract_text()
                        if text.strip():
                            # Clean up the extracted text
                            cleaned_text = self._clean_pdf_text(text)
                            if cleaned_text:
                                content.append(cleaned_text)
                    except Exception as e:
                        self.logger.warning(f"Failed to extract text from page {page_num} in {file_path}: {e}")
                        
        except Exception as e:
            self.logger.error(f"Failed to read PDF with PyPDF2 {file_path}: {e}")
            raise
            
        return '\n\n'.join(content)
    
    def _clean_pdf_text(self, text: str) -> str:
        """Clean up text extracted from PDF files."""
        if not text:
            return ""
        
        # Remove excessive whitespace
        import re
        
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # Remove lines with only whitespace
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        
        # Rejoin lines
        cleaned_text = '\n'.join(lines)
        
        # Remove common PDF artifacts
        cleaned_text = re.sub(r'^\s*\d+\s*$', '', cleaned_text, flags=re.MULTILINE)  # Remove page numbers
        cleaned_text = re.sub(r'^\s*Page \d+.*$', '', cleaned_text, flags=re.MULTILINE)  # Remove "Page X" lines
        
        return cleaned_text.strip()
    
    def _load_docx_file(self, file_path: Path) -> str:
        """Load content from a DOCX file."""
        if docx is None:
            raise ImportError("python-docx is required for DOCX support. Install with: pip install python-docx")
            
        try:
            doc = docx.Document(file_path)
            content = []
            
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    content.append(paragraph.text)
                    
            return '\n\n'.join(content)
            
        except Exception as e:
            self.logger.error(f"Failed to read DOCX {file_path}: {e}")
            raise
    
    def _extract_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract metadata from file."""
        stat = file_path.stat()
        
        metadata = {
            'filename': file_path.name,
            'file_extension': file_path.suffix.lower(),
            'file_size': stat.st_size,
            'created_time': datetime.fromtimestamp(stat.st_ctime),
            'modified_time': datetime.fromtimestamp(stat.st_mtime),
            'relative_path': str(file_path.relative_to(file_path.parent.parent))
        }
        
        # Add PDF-specific metadata if it's a PDF file
        if file_path.suffix.lower() == '.pdf':
            try:
                pdf_metadata = self._extract_pdf_metadata(file_path)
                metadata.update(pdf_metadata)
            except Exception as e:
                self.logger.warning(f"Failed to extract PDF metadata from {file_path}: {e}")
        
        return metadata
    
    def _extract_pdf_metadata(self, file_path: Path) -> Dict[str, Any]:
        """Extract PDF-specific metadata."""
        pdf_metadata = {}
        
        try:
            if fitz is not None:
                # Use PyMuPDF for better metadata extraction
                doc = fitz.open(str(file_path))
                metadata = doc.metadata
                pdf_metadata.update({
                    'pdf_title': metadata.get('title', ''),
                    'pdf_author': metadata.get('author', ''),
                    'pdf_subject': metadata.get('subject', ''),
                    'pdf_creator': metadata.get('creator', ''),
                    'pdf_pages': len(doc),
                    'pdf_encrypted': doc.needs_pass
                })
                doc.close()
            else:
                # Fallback to PyPDF2
                with open(file_path, 'rb') as f:
                    pdf_reader = PyPDF2.PdfReader(f)
                    pdf_metadata.update({
                        'pdf_pages': len(pdf_reader.pages),
                        'pdf_encrypted': pdf_reader.is_encrypted
                    })
                    
                    # Try to get document info
                    if hasattr(pdf_reader, 'metadata') and pdf_reader.metadata:
                        info = pdf_reader.metadata
                        pdf_metadata.update({
                            'pdf_title': str(info.get('/Title', '')),
                            'pdf_author': str(info.get('/Author', '')),
                            'pdf_subject': str(info.get('/Subject', '')),
                            'pdf_creator': str(info.get('/Creator', ''))
                        })
        except Exception as e:
            self.logger.warning(f"Failed to extract PDF metadata: {e}")
        
        return pdf_metadata
    
    def _generate_document_id(self, file_path: Path) -> str:
        """Generate a unique document ID based on file path and modification time."""
        # Use file path and modification time to create a unique ID
        stat = file_path.stat()
        unique_string = f"{file_path}_{stat.st_mtime}_{stat.st_size}"
        return hashlib.md5(unique_string.encode()).hexdigest()
    
    def validate_file_format(self, file_path: Path) -> bool:
        """Check if file format is supported."""
        return file_path.suffix.lower() in self.SUPPORTED_FORMATS