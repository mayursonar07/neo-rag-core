"""Basic RAG pipeline example."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_core.pipeline import RAGPipeline


def main():
    """Run basic RAG example."""
    
    # Initialize pipeline with default config
    print("Initializing RAG pipeline...")
    pipeline = RAGPipeline()
    
    print("\nPipeline configuration:")
    print(pipeline)
    
    # Example: Ingest documents
    # Uncomment and modify the path to your documents
    # print("\nIngesting documents...")
    # num_chunks = pipeline.ingest_documents("./data/documents/")
    # print(f"Created {num_chunks} chunks")
    
    # Example: Query the system
    print("\nQuerying the system...")
    query = "What is RAG?"
    
    # Non-streaming query
    result = pipeline.query(query)
    
    print(f"\nQuery: {result.query}")
    print(f"\nAnswer: {result.answer}")
    print(f"\nSources: {result.sources}")
    print(f"\nProcessing time: {result.processing_time:.2f}s")
    
    # Print retrieved chunks
    print(f"\nRetrieved {len(result.retrieved_chunks)} chunks:")
    for i, chunk_result in enumerate(result.retrieved_chunks, 1):
        print(f"\n{i}. Score: {chunk_result.score:.4f}")
        print(f"   Content: {chunk_result.chunk.content[:200]}...")
    
    # Example: Streaming query
    # print("\n\nStreaming response:")
    # for chunk in pipeline.query(query, stream=True):
    #     print(chunk, end="", flush=True)
    # print()


if __name__ == "__main__":
    main()
