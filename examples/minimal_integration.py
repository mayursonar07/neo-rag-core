"""
BARE MINIMUM INTEGRATION EXAMPLE
=================================

This is the absolute minimal code needed to use neo-rag-core in your application.
Copy this file to your project and modify as needed.

Prerequisites:
1. pip install -e /path/to/neo-rag-core
2. export OPENAI_API_KEY="sk-..."

That's it!
"""

from rag_core.pipeline import RAGPipeline

# Initialize RAG (uses default configuration)
rag = RAGPipeline()

# Optional: Ingest your documents on startup
# rag.ingest_documents("./your_documents/")

# Query the system
def ask(question: str) -> str:
    """Ask a question and get an answer."""
    result = rag.query(question)
    return result.answer

# Example usage
if __name__ == "__main__":
    # Ask a question
    answer = ask("What is RAG?")
    print(f"Answer: {answer}")
    
    # That's literally it! You now have a production-grade RAG system.
