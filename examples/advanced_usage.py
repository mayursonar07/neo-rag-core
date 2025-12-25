"""Advanced RAG example with custom components."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from rag_core.common.models import Chunk, Document
from rag_core.ingestion.base import BaseLoader
from rag_core.pipeline import RAGPipeline


# Example: Custom document loader
class CSVLoader(BaseLoader):
    """Custom CSV document loader."""
    
    def supports(self, file_path):
        """Check if file is CSV."""
        return Path(file_path).suffix.lower() == ".csv"
    
    def load(self, file_path):
        """Load CSV file."""
        import csv
        
        documents = []
        with open(file_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                # Convert row to text
                content = "\n".join([f"{k}: {v}" for k, v in row.items()])
                
                doc = Document(
                    content=content,
                    metadata={
                        "file_name": Path(file_path).name,
                        "row_number": idx + 1,
                        **row
                    },
                    source=str(file_path)
                )
                documents.append(doc)
        
        return documents


def main():
    """Run advanced RAG example."""
    
    # Initialize with custom config
    config_path = Path(__file__).parent.parent / "config" / "examples" / "hybrid_search.yaml"
    pipeline = RAGPipeline(config_path=str(config_path))
    
    print("Pipeline initialized with hybrid search configuration")
    print(pipeline)
    
    # Add custom loader
    print("\n1. Adding custom CSV loader...")
    pipeline.add_custom_loader("csv", CSVLoader)
    print("   ✓ Custom loader added")
    
    # Example: Ingest documents with progress
    print("\n2. Ingesting documents...")
    # Uncomment and modify path:
    # data_dir = Path("./data/documents")
    # if data_dir.exists():
    #     num_chunks = pipeline.ingest_documents(data_dir, recursive=True)
    #     print(f"   ✓ Created {num_chunks} chunks")
    # else:
    #     print(f"   ⚠ Directory not found: {data_dir}")
    
    # Example: Multiple queries
    print("\n3. Running queries...")
    queries = [
        "What is RAG?",
        "How does vector search work?",
        "What are the benefits of hybrid search?",
    ]
    
    for query in queries:
        print(f"\n   Query: {query}")
        
        result = pipeline.query(query)
        
        print(f"   Answer: {result.answer[:200]}...")
        print(f"   Sources: {result.sources}")
        print(f"   Retrieved chunks: {len(result.retrieved_chunks)}")
        print(f"   Processing time: {result.processing_time:.2f}s")
        
        # Show top chunk with rerank score
        if result.retrieved_chunks:
            top_chunk = result.retrieved_chunks[0]
            print(f"   Top chunk score: {top_chunk.score:.4f}", end="")
            if top_chunk.rerank_score is not None:
                print(f" (rerank: {top_chunk.rerank_score:.4f})")
            else:
                print()
    
    # Example: Streaming response
    print("\n4. Streaming response...")
    query = "Explain RAG in detail"
    print(f"   Query: {query}")
    print("   Answer: ", end="", flush=True)
    
    # Uncomment to test streaming:
    # for chunk in pipeline.query(query, stream=True):
    #     print(chunk, end="", flush=True)
    # print()
    
    # Example: Configuration updates
    print("\n5. Updating configuration...")
    
    # Change retrieval strategy to MMR
    pipeline.update_config("retrieval.strategy", "mmr")
    print("   ✓ Changed retrieval strategy to MMR")
    
    # Adjust top_k
    pipeline.update_config("retrieval.top_k", 10)
    print("   ✓ Increased top_k to 10")
    
    # Query with new config
    result = pipeline.query("Test query with MMR")
    print(f"   ✓ Query completed with {len(result.retrieved_chunks)} diverse chunks")
    
    # Example: Get current configuration
    print("\n6. Current configuration:")
    current_config = pipeline.get_config("retrieval")
    print(f"   Retrieval strategy: {current_config.get('strategy')}")
    print(f"   Top K: {current_config.get('top_k')}")
    print(f"   MMR lambda: {current_config.get('mmr', {}).get('lambda_mult')}")
    
    print("\n✓ Advanced example completed!")


if __name__ == "__main__":
    main()
