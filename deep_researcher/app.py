from src.config import VECTOR_DB_PATH, LOG_LEVEL, EMBEDDING_MODEL_NAME, TRANSFORMER_MODEL_NAME
"""
Deep Researcher Agent - Interactive CLI Application

This is the main command-line interface for the Deep Researcher Agent,
providing interactive querying capabilities with multi-step reasoning.
"""

import sys
import argparse
import logging
from pathlib import Path
import time
from typing import Optional

# Add current directory to path
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from src.research_agent import ResearchAgent
from src.data_models import ResearchResult


class DeepResearcherCLI:
    """Interactive CLI for the Deep Researcher Agent."""
    
    def __init__(self, 
            storage_path: str = None,
            enable_transformer: bool = False,
            log_level: str = None):
        """
        Initialize the CLI application.
        
        Args:
            storage_path: Path to storage directory
            enable_transformer: Whether to enable transformer model
            log_level: Logging level
        """
        self.storage_path = storage_path or VECTOR_DB_PATH
        self.enable_transformer = enable_transformer

        # Setup logging
        self._setup_logging(log_level or LOG_LEVEL)
        self.logger = logging.getLogger(__name__)

        # Initialize research agent
        self.agent = None
        self.conversation_history = []
        self.last_result = None

        # CLI state
        self.running = True

    def _setup_logging(self, log_level: str):
        """Setup logging configuration."""
        logging.basicConfig(
            level=getattr(logging, log_level.upper()),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler('deep_researcher.log'),
                logging.StreamHandler(sys.stdout) if log_level == "DEBUG" else logging.NullHandler()
            ]
        )
    
    def start(self):
        """Start the interactive CLI."""
        self._print_banner()
        
        try:
            # Initialize the research agent
            print("🔄 Initializing Deep Researcher Agent...")
            self.agent = ResearchAgent(
                storage_path=self.storage_path,
                enable_transformer=self.enable_transformer
            )
            
            # Check system status
            status = self.agent.get_system_status()
            if not status['initialized']:
                print(f"❌ Failed to initialize: {status.get('initialization_error', 'Unknown error')}")
                return
            
            # Print system info
            self._print_system_info(status)
            
            # Start interactive loop
            self._interactive_loop()
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
        except Exception as e:
            print(f"\n❌ Fatal error: {e}")
            self.logger.error(f"Fatal error in CLI: {e}", exc_info=True)
        finally:
            if self.agent:
                self.agent.shutdown()
    
    def _print_banner(self):
        """Print application banner."""
        banner = """
╔══════════════════════════════════════════════════════════════╗
║                    Deep Researcher Agent                     ║
║              Local AI-Powered Research System                ║
╚══════════════════════════════════════════════════════════════╝

🔍 Intelligent document search and analysis
🧠 Multi-step reasoning for complex queries  
📚 Fully offline operation with local models
💡 Interactive follow-up questions supported
        """
        print(banner)
    
    def _print_system_info(self, status: dict):
        """Print system initialization information."""
        print("✅ System initialized successfully!")
        
        components = status.get('components', {})
        
        # Vector database info
        if 'vector_database' in components:
            db_info = components['vector_database']
            print(f"📊 Vector Database: {db_info.get('total_vectors', 0)} documents indexed")
        
        # Embedding model info
        if 'embedding_generator' in components:
            emb_info = components['embedding_generator']
            print(f"🔤 Embedding Model: {emb_info.get('model_name', 'Unknown')}")
        
        # Transformer model info
        if 'transformer_model' in components:
            trans_info = components['transformer_model']
            print(f"🤖 Transformer Model: {trans_info.get('model_name', 'Unknown')}")
        else:
            print("🤖 Transformer Model: Disabled (using template-based synthesis)")
        
        print()
    
    def _interactive_loop(self):
        """Main interactive loop."""
        print("💬 Ready for your questions! Type 'help' for commands or 'quit' to exit.\n")
        
        while self.running:
            try:
                # Get user input
                query = input("🔍 Your question: ").strip()
                
                if not query:
                    continue
                
                # Handle commands
                if self._handle_command(query):
                    continue
                
                # Process research query
                self._process_query(query)
                
            except KeyboardInterrupt:
                print("\n\n👋 Goodbye!")
                break
            except EOFError:
                print("\n\n👋 Goodbye!")
                break
            except Exception as e:
                print(f"\n❌ Error: {e}")
                self.logger.error(f"Error in interactive loop: {e}")
    
    def _handle_command(self, query: str) -> bool:
        """
        Handle special commands.
        
        Args:
            query: User input
            
        Returns:
            True if command was handled, False otherwise
        """
        query_lower = query.lower()
        
        if query_lower in ['quit', 'exit', 'q']:
            self.running = False
            return True
        
        elif query_lower in ['help', 'h']:
            self._print_help()
            return True
        
        elif query_lower in ['status', 'info']:
            self._print_status()
            return True
        
        elif query_lower in ['history']:
            self._print_history()
            return True
        
        elif query_lower in ['clear', 'cls']:
            self._clear_screen()
            return True
        
        elif query_lower.startswith('suggest'):
            self._handle_suggestions(query)
            return True
        
        elif query_lower in ['reload']:
            self._reload_index()
            return True
        
        elif query_lower.startswith('export'):
            self._handle_export(query)
            return True
        
        return False
    
    def _process_query(self, query: str):
        """Process a research query."""
        print(f"\n🔄 Researching: '{query}'")
        print("⏳ Please wait...\n")
        
        start_time = time.time()
        
        try:
            # Determine if this is a follow-up
            is_follow_up = any(word in query.lower() for word in ['also', 'additionally', 'furthermore', 'follow up'])
            
            if is_follow_up and self.last_result:
                # Process as follow-up
                result = self.agent.ask_follow_up(
                    original_query=self.conversation_history[-1]['query'] if self.conversation_history else "",
                    follow_up_query=query,
                    previous_result=self.last_result
                )
            else:
                # Process as new query
                result = self.agent.research(query)
            
            # Display results
            self._display_result(result)
            
            # Store in history
            self.conversation_history.append({
                'query': query,
                'result': result,
                'timestamp': time.time()
            })
            self.last_result = result
            
            # Suggest follow-up questions
            self._suggest_follow_ups(query)
            
        except Exception as e:
            print(f"❌ Research failed: {e}")
            self.logger.error(f"Research failed for query '{query}': {e}")
    
    def _display_result(self, result: ResearchResult):
        """Display research results."""
        print("📋 Research Results")
        print("=" * 50)
        
        # Main response
        print(f"📝 Response:")
        print(f"{result.response}\n")
        
        # Confidence and sources
        confidence_emoji = "🟢" if result.confidence_score > 0.7 else "🟡" if result.confidence_score > 0.4 else "🔴"
        print(f"{confidence_emoji} Confidence: {result.confidence_score:.2f}")
        print(f"📚 Sources: {len(result.sources)}")
        
        # Show top sources
        if result.sources:
            print(f"\n📖 Top Sources:")
            for i, source in enumerate(result.sources[:3], 1):
                doc_name = source.document_metadata.get('filename', f'Source_{i}')
                score = source.similarity_score
                preview = source.chunk.content[:100] + "..." if len(source.chunk.content) > 100 else source.chunk.content
                print(f"  {i}. {doc_name} (relevance: {score:.3f})")
                print(f"     Preview: {preview}")
        
        # Show reasoning steps if available
        if result.reasoning_steps and len(result.reasoning_steps) > 2:
            print(f"\n🧠 Reasoning Process:")
            for i, step in enumerate(result.reasoning_steps[-3:], 1):  # Show last 3 steps
                print(f"  {i}. {step}")
        
        print("\n" + "=" * 50 + "\n")
    
    def _suggest_follow_ups(self, query: str):
        """Suggest follow-up questions."""
        try:
            suggestions = self.agent.suggest_related_queries(query)
            
            if suggestions:
                print("💡 Suggested follow-up questions:")
                for i, suggestion in enumerate(suggestions[:3], 1):
                    print(f"  {i}. {suggestion}")
                print()
        except Exception as e:
            self.logger.error(f"Failed to generate suggestions: {e}")
    
    def _print_help(self):
        """Print help information."""
        help_text = """
🆘 Deep Researcher Agent - Help

Commands:
  help, h          - Show this help message
  status, info     - Show system status
  history          - Show conversation history
  clear, cls       - Clear screen
  suggest <query>  - Get query suggestions
  reload           - Reload document index
  export markdown  - Export last result to Markdown
  export pdf       - Export last result to PDF
  quit, exit, q    - Exit the application

Usage Tips:
  • Ask natural language questions about your documents
  • Use follow-up questions with words like "also", "additionally"
  • Complex queries will automatically use multi-step reasoning
  • The system works entirely offline with local models

Examples:
  "What is artificial intelligence?"
  "Compare solar and wind energy technologies"
  "How does machine learning contribute to climate solutions?"
        """
        print(help_text)
    
    def _print_status(self):
        """Print current system status."""
        try:
            status = self.agent.get_system_status()
            
            print("\n📊 System Status")
            print("=" * 30)
            print(f"Initialized: {'✅' if status['initialized'] else '❌'}")
            
            components = status.get('components', {})
            
            if 'vector_database' in components:
                db_info = components['vector_database']
                print(f"Documents: {db_info.get('total_vectors', 0)}")
                print(f"Index Type: {db_info.get('index_type', 'Unknown')}")
            
            if 'embedding_generator' in components:
                emb_info = components['embedding_generator']
                print(f"Embedding Model: {emb_info.get('model_name', 'Unknown')}")
                print(f"Cache Size: {emb_info.get('cache_size', 0)}")
            
            print(f"Queries Processed: {len(self.conversation_history)}")
            print()
            
        except Exception as e:
            print(f"❌ Failed to get status: {e}")
    
    def _print_history(self):
        """Print conversation history."""
        if not self.conversation_history:
            print("📝 No conversation history yet.\n")
            return
        
        print(f"\n📝 Conversation History ({len(self.conversation_history)} queries)")
        print("=" * 50)
        
        for i, entry in enumerate(self.conversation_history[-5:], 1):  # Show last 5
            query = entry['query']
            confidence = entry['result'].confidence_score
            timestamp = time.strftime('%H:%M:%S', time.localtime(entry['timestamp']))
            
            confidence_emoji = "🟢" if confidence > 0.7 else "🟡" if confidence > 0.4 else "🔴"
            print(f"{i}. [{timestamp}] {query}")
            print(f"   {confidence_emoji} Confidence: {confidence:.2f}")
        
        print()
    
    def _clear_screen(self):
        """Clear the screen."""
        import os
        os.system('cls' if os.name == 'nt' else 'clear')
        self._print_banner()
    
    def _handle_suggestions(self, query: str):
        """Handle suggestion requests."""
        parts = query.split(' ', 1)
        if len(parts) > 1:
            search_query = parts[1]
            suggestions = self.agent.suggest_related_queries(search_query)
            
            print(f"\n💡 Suggestions for '{search_query}':")
            for i, suggestion in enumerate(suggestions, 1):
                print(f"  {i}. {suggestion}")
            print()
        else:
            print("Usage: suggest <your query>")
    
    def _reload_index(self):
        """Reload the document index."""
        print("🔄 Reloading document index...")
        
        try:
            success = self.agent.reload_index()
            if success:
                print("✅ Index reloaded successfully!")
            else:
                print("❌ Failed to reload index.")
        except Exception as e:
            print(f"❌ Error reloading index: {e}")
    
    def _handle_export(self, command: str):
        """Handle export commands."""
        try:
            from src.markdown_exporter import MarkdownExporter
            from src.pdf_exporter import PDFExporter
            
            parts = command.split()
            
            if len(parts) < 2:
                print("Usage: export [markdown|pdf] [--filename <name>]")
                return
            
            format_type = parts[1].lower()
            
            # Parse filename if provided
            filename = None
            if '--filename' in parts:
                idx = parts.index('--filename')
                if idx + 1 < len(parts):
                    filename = parts[idx + 1]
            
            if not self.last_result:
                print("❌ No research result to export. Please run a query first.")
                return
            
            print(f"📄 Exporting to {format_type.upper()}...")
            
            if format_type == 'markdown':
                exporter = MarkdownExporter("./exports")
                filepath = exporter.export_research_result(
                    self.last_result,
                    filename=filename,
                    include_sources=True,
                    include_reasoning=True
                )
                print(f"✅ Exported to: {filepath}")
                
            elif format_type == 'pdf':
                try:
                    exporter = PDFExporter("./exports")
                    filepath = exporter.export_research_result(
                        self.last_result,
                        filename=filename,
                        include_sources=True,
                        include_reasoning=True
                    )
                    print(f"✅ Exported to: {filepath}")
                except ImportError:
                    print("❌ PDF export requires reportlab. Install with: pip install reportlab")
                    
            else:
                print("❌ Unsupported format. Use 'markdown' or 'pdf'")
                
        except Exception as e:
            print(f"❌ Export failed: {e}")
            self.logger.error(f"Export error: {e}")


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Deep Researcher Agent - Interactive CLI")
    
    parser.add_argument(
        "--storage_path",
        type=str,
        default="./storage",
        help="Path to storage directory"
    )
    
    parser.add_argument(
        "--enable_transformer",
        action="store_true",
        default=True,
        help="Enable local transformer model for enhanced synthesis (default: enabled)"
    )
    
    parser.add_argument(
        "--log_level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging level"
    )
    
    args = parser.parse_args()
    
    # Check if storage directory exists
    storage_path = Path(args.storage_path)
    if not storage_path.exists():
        print(f"❌ Storage directory not found: {storage_path}")
        print("Please run the ingestion pipeline first:")
        print("  python ingestion.py --data_path ./data --output_path ./storage")
        print("  python build_index.py --storage_path ./storage")
        return 1
    
    # Check if vector index exists
    index_path = storage_path / "vector_index"
    if not index_path.exists():
        print(f"❌ Vector index not found: {index_path}")
        print("Please build the vector index first:")
        print("  python build_index.py --storage_path ./storage")
        return 1
    
    # Ask user for synthesis mode
    print("\nChoose answer synthesis mode:")
    print("  1. Transformer model (richer, more natural answers, but may be generic if not fine-tuned)")
    print("  2. Template-based (factual, extractive answers from your documents)")
    mode = input("Enter 1 for transformer or 2 for template-based [1/2]: ").strip()
    if mode == '2':
        enable_transformer = False
    else:
        enable_transformer = True

    try:
        cli = DeepResearcherCLI(
            storage_path=args.storage_path,
            enable_transformer=enable_transformer,
            log_level=args.log_level
        )
        cli.start()
        return 0
    except Exception as e:
        print(f"❌ Failed to start CLI: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())