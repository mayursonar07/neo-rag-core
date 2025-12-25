"""Document ingestion manager."""

from pathlib import Path
from typing import Dict, List, Optional, Type, Union

from rag_core.common.logger import rag_logger
from rag_core.common.models import Document
from rag_core.common.utils import get_file_extension
from rag_core.ingestion.base import BaseLoader
from rag_core.ingestion.loaders import (
    DOCXLoader,
    HTMLLoader,
    JSONLoader,
    MarkdownLoader,
    PDFLoader,
    TXTLoader,
)


class DocumentIngestion:
    """Manages document loading and preprocessing."""
    
    # Registry of loaders
    LOADERS: Dict[str, Type[BaseLoader]] = {
        "pdf": PDFLoader,
        "docx": DOCXLoader,
        "txt": TXTLoader,
        "html": HTMLLoader,
        "markdown": MarkdownLoader,
        "json": JSONLoader,
    }
    
    def __init__(self, config: Dict):
        """
        Initialize document ingestion.
        
        Args:
            config: Ingestion configuration
        """
        self.config = config
        self.enabled_loaders = config.get("loaders", list(self.LOADERS.keys()))
        self.preprocessing_config = config.get("preprocessing", {})
        
        # Initialize loaders
        self.loaders: List[BaseLoader] = []
        for loader_name in self.enabled_loaders:
            if loader_name in self.LOADERS:
                loader_class = self.LOADERS[loader_name]
                self.loaders.append(loader_class(**config))
            else:
                rag_logger.warning(f"Unknown loader: {loader_name}")
    
    def load_file(self, file_path: Union[str, Path]) -> List[Document]:
        """
        Load a single file.
        
        Args:
            file_path: Path to file
            
        Returns:
            List of documents
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # Find appropriate loader
        loader = self._get_loader(file_path)
        if loader is None:
            raise ValueError(f"No loader found for file: {file_path}")
        
        # Load documents
        documents = loader.load(file_path)
        
        # Preprocess documents
        if self.preprocessing_config.get("remove_noise", True):
            documents = self._preprocess_documents(documents)
        
        return documents
    
    def load_directory(
        self,
        directory: Union[str, Path],
        recursive: bool = True,
        file_pattern: Optional[str] = None
    ) -> List[Document]:
        """
        Load all documents from a directory.
        
        Args:
            directory: Directory path
            recursive: Whether to search recursively
            file_pattern: Optional file pattern (e.g., "*.pdf")
            
        Returns:
            List of all documents
        """
        directory = Path(directory)
        
        if not directory.exists() or not directory.is_dir():
            raise ValueError(f"Invalid directory: {directory}")
        
        all_documents = []
        
        # Get all files
        if recursive:
            files = directory.rglob(file_pattern or "*")
        else:
            files = directory.glob(file_pattern or "*")
        
        files = [f for f in files if f.is_file()]
        
        rag_logger.info(f"Found {len(files)} files in {directory}")
        
        # Load each file
        for file_path in files:
            try:
                if self._get_loader(file_path) is not None:
                    documents = self.load_file(file_path)
                    all_documents.extend(documents)
            except Exception as e:
                rag_logger.error(f"Error loading {file_path}: {str(e)}")
                continue
        
        rag_logger.info(f"Loaded {len(all_documents)} documents from {directory}")
        return all_documents
    
    def _get_loader(self, file_path: Path) -> Optional[BaseLoader]:
        """
        Get appropriate loader for file.
        
        Args:
            file_path: File path
            
        Returns:
            Loader instance or None
        """
        for loader in self.loaders:
            if loader.supports(file_path):
                return loader
        return None
    
    def _preprocess_documents(self, documents: List[Document]) -> List[Document]:
        """
        Preprocess documents.
        
        Args:
            documents: List of documents
            
        Returns:
            Preprocessed documents
        """
        min_length = self.preprocessing_config.get("min_text_length", 50)
        normalize = self.preprocessing_config.get("normalize", True)
        
        processed_docs = []
        
        for doc in documents:
            # Filter by minimum length
            if len(doc.content) < min_length:
                rag_logger.debug(f"Skipping short document: {len(doc.content)} chars")
                continue
            
            # Normalize text
            if normalize:
                doc.content = doc.content.strip()
            
            processed_docs.append(doc)
        
        return processed_docs
    
    def add_loader(self, name: str, loader_class: Type[BaseLoader]) -> None:
        """
        Add a custom loader.
        
        Args:
            name: Loader name
            loader_class: Loader class
        """
        self.LOADERS[name] = loader_class
        if name in self.enabled_loaders:
            self.loaders.append(loader_class(**self.config))
        
        rag_logger.info(f"Added custom loader: {name}")
