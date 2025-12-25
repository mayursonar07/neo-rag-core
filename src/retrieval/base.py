"""Base vector store interface."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from rag_core.common.models import Chunk, RetrievalResult


class BaseVectorStore(ABC):
    """Base class for vector store implementations."""
    
    def __init__(self, config: Dict):
        """
        Initialize vector store.
        
        Args:
            config: Vector store configuration
        """
        self.config = config
        self.index_name = config.get("index_name", "rag_documents")
    
    @abstractmethod
    def add_chunks(self, chunks: List[Chunk]) -> None:
        """
        Add chunks to vector store.
        
        Args:
            chunks: List of chunks with embeddings
        """
        pass
    
    @abstractmethod
    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        score_threshold: float = 0.0,
        filters: Optional[Dict] = None
    ) -> List[RetrievalResult]:
        """
        Search for similar chunks.
        
        Args:
            query_embedding: Query embedding vector
            top_k: Number of results to return
            score_threshold: Minimum similarity score
            filters: Optional metadata filters
            
        Returns:
            List of retrieval results
        """
        pass
    
    @abstractmethod
    def delete(self, chunk_ids: List[str]) -> None:
        """
        Delete chunks by ID.
        
        Args:
            chunk_ids: List of chunk IDs to delete
        """
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all chunks from the vector store."""
        pass
    
    @abstractmethod
    def persist(self) -> None:
        """Persist the vector store to disk."""
        pass
