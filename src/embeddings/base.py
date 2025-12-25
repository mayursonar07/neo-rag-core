"""Base embedding interface."""

from abc import ABC, abstractmethod
from typing import Dict, List

from rag_core.common.models import Chunk


class BaseEmbedding(ABC):
    """Base class for embedding providers."""
    
    def __init__(self, config: Dict):
        """
        Initialize embedding provider.
        
        Args:
            config: Embedding configuration
        """
        self.config = config
        self.model = config.get("model", "")
        self.dimensions = config.get("dimensions", 1536)
    
    @abstractmethod
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of documents.
        
        Args:
            texts: List of text strings
            
        Returns:
            List of embeddings
        """
        pass
    
    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """
        Embed a query string.
        
        Args:
            text: Query text
            
        Returns:
            Query embedding
        """
        pass
    
    def embed_chunks(self, chunks: List[Chunk]) -> List[Chunk]:
        """
        Embed chunks in place.
        
        Args:
            chunks: List of chunks
            
        Returns:
            Chunks with embeddings
        """
        texts = [chunk.content for chunk in chunks]
        embeddings = self.embed_documents(texts)
        
        for chunk, embedding in zip(chunks, embeddings):
            chunk.embedding = embedding
        
        return chunks
