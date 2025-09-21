"""
Example script showing how to use the export functionality programmatically.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.research_agent import ResearchAgent
from src.markdown_exporter import MarkdownExporter
from src.pdf_exporter import PDFExporter

def export_research_example():
    """Example of how to export research results."""
    
    # Initialize the research agent
    agent = ResearchAgent(storage_path="./storage")
    
    # Perform a research query
    query = "What is artificial intelligence?"
    result = agent.research(query)
    
    print(f"Research completed with confidence: {result.confidence_score:.2f}")
    
    # Export to Markdown
    print("\n📄 Exporting to Markdown...")
    markdown_exporter = MarkdownExporter("./exports")
    markdown_file = markdown_exporter.export_research_result(
        result,
        filename="ai_research.md",
        include_sources=True,
        include_reasoning=True
    )
    print(f"✅ Markdown exported to: {markdown_file}")
    
    # Export to PDF (requires reportlab)
    try:
        print("\n📄 Exporting to PDF...")
        pdf_exporter = PDFExporter("./exports")
        pdf_file = pdf_exporter.export_research_result(
            result,
            filename="ai_research.pdf",
            include_sources=True,
            include_reasoning=True
        )
        print(f"✅ PDF exported to: {pdf_file}")
    except ImportError:
        print("❌ PDF export requires reportlab. Install with: pip install reportlab")
    
    # Export multiple results as a report
    queries = [
        "What is artificial intelligence?",
        "How does machine learning work?",
        "What are AI applications?"
    ]
    
    results = []
    for q in queries:
        r = agent.research(q)
        results.append(r)
    
    # Create comprehensive report
    print("\n📊 Creating comprehensive report...")
    report_file = markdown_exporter.export_multiple_results(
        results,
        title="AI Research Report",
        filename="comprehensive_ai_report.md"
    )
    print(f"✅ Report exported to: {report_file}")

if __name__ == "__main__":
    export_research_example()