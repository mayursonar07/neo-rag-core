"""
Quick Start Script for RAG-Core
Run this to verify installation and test basic functionality.
"""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


def print_header(text):
    """Print formatted header."""
    print("\n" + "=" * 70)
    print(f"  {text}")
    print("=" * 70)


def check_dependencies():
    """Check if required dependencies are installed."""
    print_header("1. Checking Dependencies")
    
    required = {
        "yaml": "pyyaml",
        "dotenv": "python-dotenv",
        "pydantic": "pydantic",
        "loguru": "loguru",
    }
    
    missing = []
    for module, package in required.items():
        try:
            __import__(module.replace("-", "_"))
            print(f"  ✓ {package}")
        except ImportError:
            print(f"  ✗ {package} (missing)")
            missing.append(package)
    
    if missing:
        print(f"\n  Install missing packages:")
        print(f"  pip install {' '.join(missing)}")
        return False
    
    print("\n  All core dependencies installed!")
    return True


def check_env_file():
    """Check if .env file exists."""
    print_header("2. Checking Environment Configuration")
    
    env_file = Path(".env")
    env_example = Path(".env.example")
    
    if not env_file.exists():
        if env_example.exists():
            print(f"  ⚠ .env file not found")
            print(f"  Creating .env from .env.example...")
            env_file.write_text(env_example.read_text())
            print(f"  ✓ Created .env file")
            print(f"\n  Please edit .env and add your API keys:")
            print(f"    - OPENAI_API_KEY (required for default config)")
        else:
            print(f"  ✗ .env file not found and .env.example missing")
            return False
    else:
        print(f"  ✓ .env file exists")
        
        # Check for API keys
        env_content = env_file.read_text()
        if "OPENAI_API_KEY=your_" in env_content or "OPENAI_API_KEY=" not in env_content:
            print(f"  ⚠ OPENAI_API_KEY not configured")
            print(f"  Edit .env and add your OpenAI API key")
        else:
            print(f"  ✓ API keys configured")
    
    return True


def test_import():
    """Test importing RAG-Core."""
    print_header("3. Testing RAG-Core Import")
    
    try:
        from rag_core.pipeline import RAGPipeline
        print(f"  ✓ RAGPipeline imported successfully")
        
        from rag_core.common.models import Document, Chunk
        print(f"  ✓ Data models imported successfully")
        
        from rag_core.common.config import ConfigManager
        print(f"  ✓ ConfigManager imported successfully")
        
        return True
        
    except ImportError as e:
        print(f"  ✗ Import failed: {e}")
        print(f"\n  Try installing the package:")
        print(f"  pip install -e .")
        return False


def test_pipeline_init():
    """Test pipeline initialization."""
    print_header("4. Testing Pipeline Initialization")
    
    try:
        from rag_core.pipeline import RAGPipeline
        
        print(f"  Initializing pipeline with default config...")
        pipeline = RAGPipeline()
        
        print(f"  ✓ Pipeline initialized successfully")
        print(f"\n  Configuration:")
        print(f"    - Chunking: {pipeline.config.chunking.get('strategy')}")
        print(f"    - Embeddings: {pipeline.config.embeddings.get('provider')}")
        print(f"    - Vector Store: {pipeline.config.vector_store.get('type')}")
        print(f"    - Retrieval: {pipeline.config.retrieval.get('strategy')}")
        print(f"    - Generation: {pipeline.config.generation.get('llm', {}).get('provider')}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Pipeline initialization failed: {e}")
        return False


def test_document_processing():
    """Test document processing."""
    print_header("5. Testing Document Processing")
    
    try:
        from rag_core.common.models import Document
        from rag_core.chunking import ChunkingManager
        
        # Create test document
        doc = Document(
            content="This is a test document. It has multiple sentences. "
                   "We will use it to test chunking functionality. "
                   "RAG systems are powerful tools for information retrieval.",
            metadata={"source": "test"}
        )
        
        print(f"  ✓ Created test document")
        
        # Test chunking
        config = {
            "strategy": "semantic",
            "params": {
                "chunk_size": 50,
                "overlap": 10
            }
        }
        
        chunker = ChunkingManager(config)
        chunks = chunker.chunk_document(doc)
        
        print(f"  ✓ Chunking successful: {len(chunks)} chunks created")
        
        return True
        
    except Exception as e:
        print(f"  ✗ Document processing failed: {e}")
        return False


def print_next_steps():
    """Print next steps for the user."""
    print_header("Next Steps")
    
    print("""
  1. Configure your environment:
     - Edit .env and add API keys
     - Review config/default.yaml
  
  2. Add your documents:
     - Create a 'data/documents' folder
     - Add PDF, DOCX, TXT, or Markdown files
  
  3. Run the basic example:
     python examples/basic_usage.py
  
  4. Try ingesting documents:
     from rag_core.pipeline import RAGPipeline
     pipeline = RAGPipeline()
     pipeline.ingest_documents("./data/documents/")
     result = pipeline.query("Your question here")
  
  5. Explore advanced features:
     - Custom loaders (examples/advanced_usage.py)
     - Different chunking strategies
     - Hybrid search and reranking
     - Multiple vector stores
  
  6. Read the documentation:
     - README.md: Overview and features
     - DEPLOYMENT.md: Production deployment guide
     - PROJECT_STRUCTURE.md: Code organization
  
  For help and support:
  - Check the examples/ folder
  - Review configuration in config/ folder
  - Read the inline documentation
    """)


def main():
    """Run quick start checks."""
    print("\n" + "=" * 70)
    print("  RAG-Core Quick Start")
    print("=" * 70)
    
    all_passed = True
    
    # Run checks
    all_passed &= check_dependencies()
    all_passed &= check_env_file()
    all_passed &= test_import()
    all_passed &= test_pipeline_init()
    all_passed &= test_document_processing()
    
    # Summary
    print_header("Summary")
    
    if all_passed:
        print("\n  ✓ All checks passed!")
        print("  RAG-Core is ready to use!")
    else:
        print("\n  ⚠ Some checks failed")
        print("  Please review the errors above and fix them")
    
    print_next_steps()


if __name__ == "__main__":
    main()
