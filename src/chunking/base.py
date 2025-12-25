"""Base chunker interface."""

from abc import ABC, abstractmethod
from typing import Dict, List

from rag_core.common.models import Chunk, Document


class BaseChunker(ABC):
    """Base class for text chunking strategies."""
    
    def __init__(self, config: Dict):
        """
        Initialize chunker.
        
        Args:
            config: Chunking configuration
        """
        self.config = config
    
    @abstractmethod
    def chunk(self, document: Document) -> List[Chunk]:
        """
        Chunk a document into smaller pieces.
        
        Args:
            document: Document to chunk
            
        Returns:
            List of chunks
        """
        pass
