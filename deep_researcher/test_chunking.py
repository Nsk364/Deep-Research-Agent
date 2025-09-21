#!/usr/bin/env python3
"""
Test chunking functionality to debug why only 1 chunk per document.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.text_chunker import TextChunker, ChunkingConfig
from src.data_models import Document
from datetime import datetime

def test_chunking():
    """Test chunking on a sample document."""
    
    print("🔍 Testing Text Chunking")
    print("=" * 50)
    
    # Read cybersecurity document
    cybersecurity_file = Path("data/cybersecurity_guide.txt")
    if not cybersecurity_file.exists():
        print("❌ Cybersecurity file not found")
        return
    
    with open(cybersecurity_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"📄 Document length: {len(content)} characters")
    print(f"📄 Document word count: {len(content.split())} words")
    
    # Create document object
    doc = Document(
        id="test_doc",
        content=content,
        metadata={"filename": "cybersecurity_guide.txt"},
        file_path=str(cybersecurity_file),
        created_at=datetime.now()
    )
    
    # Test different chunking configurations
    configs = [
        ChunkingConfig(chunk_size=512, overlap_size=50, respect_paragraphs=True),
        ChunkingConfig(chunk_size=1000, overlap_size=100, respect_paragraphs=True),
        ChunkingConfig(chunk_size=2000, overlap_size=200, respect_paragraphs=True),
        ChunkingConfig(chunk_size=512, overlap_size=50, respect_paragraphs=False, respect_sentences=True),
    ]
    
    for i, config in enumerate(configs):
        print(f"\n🧪 Test {i+1}: chunk_size={config.chunk_size}, overlap={config.overlap_size}, paragraphs={config.respect_paragraphs}")
        
        chunker = TextChunker(config)
        chunks = chunker.chunk_text(doc)
        
        print(f"   📊 Created {len(chunks)} chunks")
        
        for j, chunk in enumerate(chunks):
            print(f"   Chunk {j+1}: {len(chunk.content)} chars")
            print(f"      Preview: {chunk.content[:100]}...")
            if j >= 2:  # Only show first 3 chunks
                break

if __name__ == "__main__":
    test_chunking()