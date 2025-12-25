"""Base loader interface for document ingestion."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import List, Union

from rag_core.common.models import Document


class BaseLoader(ABC):
    """Base class for document loaders."""
    
    def __init__(self, **kwargs):
        """
        Initialize loader.
        
        Args:
            **kwargs: Additional configuration options
        """
        self.config = kwargs
    
    @abstractmethod
    def load(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load documents from file.
        
        Args:
            file_path: Path to file
            
        Returns:
            List of documents
        """
        pass
    
    @abstractmethod
    def supports(self, file_path: Union[str, Path]) -> bool:
        """
        Check if loader supports the file type.
        
        Args:
            file_path: Path to file
            
        Returns:
            True if supported
        """
        pass
