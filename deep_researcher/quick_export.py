"""
Quick export script - run directly from PowerShell to export research results.
"""

import sys
from pathlib import Path

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

def quick_export():
    """Quick export of a research query."""
    
    print("🚀 Deep Researcher - Quick Export")
    print("=" * 40)
    
    try:
        from src.research_agent import ResearchAgent
        from src.markdown_exporter import MarkdownExporter
        
        # Initialize agent
        print("1. Initializing research agent...")
        agent = ResearchAgent(storage_path="./storage")
        
        # Get query from user
        query = input("Enter your research question: ").strip()
        
        if not query:
            query = "What is artificial intelligence?"  # Default query
            print(f"Using default query: {query}")
        
        # Perform research
        print(f"\n2. Researching: '{query}'")
        result = agent.research(query)
        
        print(f"   ✓ Confidence: {result.confidence_score:.2f}")
        print(f"   ✓ Sources: {len(result.sources)}")
        
        # Export to Markdown
        print("\n3. Exporting to Markdown...")
        markdown_exporter = MarkdownExporter("./exports")
        
        markdown_file = markdown_exporter.export_research_result(
            result,
            include_sources=True,
            include_reasoning=True
        )
        
        print(f"   ✅ Exported to: {markdown_file}")
        
        # Try PDF export
        try:
            print("\n4. Exporting to PDF...")
            from src.pdf_exporter import PDFExporter
            
            pdf_exporter = PDFExporter("./exports")
            pdf_file = pdf_exporter.export_research_result(
                result,
                include_sources=True,
                include_reasoning=True
            )
            
            print(f"   ✅ Exported to: {pdf_file}")
            
        except ImportError:
            print("   ⚠️  PDF export requires reportlab: pip install reportlab")
        except Exception as e:
            print(f"   ❌ PDF export failed: {e}")
        
        print(f"\n🎉 Export completed!")
        print(f"📁 Check the './exports/' directory for your files")
        
        return True
        
    except Exception as e:
        print(f"❌ Export failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    quick_export()