"""Main RAG pipeline orchestrating all components."""

import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

from rag_core.chunking import ChunkingManager
from rag_core.common.config import ConfigManager
from rag_core.common.logger import LoggerManager, rag_logger
from rag_core.common.models import Chunk, Document, QueryResult
from rag_core.embeddings import EmbeddingManager
from rag_core.generation import GenerationManager
from rag_core.ingestion import DocumentIngestion
from rag_core.reranking import RerankingManager
from rag_core.retrieval import RetrievalManager


class RAGPipeline:
    """Main RAG pipeline class."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize RAG pipeline.
        
        Args:
            config_path: Path to configuration file
        """
        # Load configuration
        self.config_manager = ConfigManager(config_path)
        self.config = self.config_manager.config
        
        # Configure logging
        logger_manager = LoggerManager()
        logging_config = self.config.logging or {}
        logger_manager.configure(logging_config)
        
        rag_logger.info("Initializing RAG pipeline...")
        
        # Initialize components
        self.ingestion = DocumentIngestion(self.config.ingestion)
        self.chunking = ChunkingManager(self.config.chunking)
        self.embeddings = EmbeddingManager(self.config.embeddings)
        
        # Get embedding dimensions
        embedding_dims = self.config.embeddings.get("dimensions", 1536)
        
        self.retrieval = RetrievalManager(
            self.config.vector_store,
            self.config.retrieval,
            embedding_dims
        )
        
        # CRITICAL: Set embedding function for LangChain vector stores
        self.retrieval.set_embedding_function(self.embeddings.provider)
        
        self.reranking = RerankingManager(self.config.reranking)
        self.generation = GenerationManager(self.config.generation)
        
        rag_logger.info("RAG pipeline initialized successfully")
    
    def ingest_documents(
        self,
        source: Union[str, Path, List[Union[str, Path]]],
        recursive: bool = True
    ) -> int:
        """
        Ingest documents from files or directories.
        
        Args:
            source: File path, directory path, or list of paths
            recursive: Whether to search directories recursively
            
        Returns:
            Number of chunks created
        """
        start_time = time.time()
        rag_logger.info(f"Starting document ingestion from: {source}")
        
        # Load documents
        documents = []
        
        if isinstance(source, list):
            for path in source:
                documents.extend(self._load_source(path, recursive))
        else:
            documents = self._load_source(source, recursive)
        
        if not documents:
            rag_logger.warning("No documents loaded")
            return 0
        
        # Chunk documents
        rag_logger.info(f"Chunking {len(documents)} documents...")
        chunks = self.chunking.chunk_documents(documents)
        
        if not chunks:
            rag_logger.warning("No chunks created")
            return 0
        
        # Embed chunks
        rag_logger.info(f"Embedding {len(chunks)} chunks...")
        chunks = self.embeddings.embed_chunks(chunks)
        
        # Add to vector store
        rag_logger.info(f"Adding {len(chunks)} chunks to vector store...")
        self.retrieval.add_chunks(chunks)
        
        # Persist
        self.retrieval.persist()
        
        elapsed = time.time() - start_time
        rag_logger.info(
            f"Ingestion complete: {len(documents)} documents -> "
            f"{len(chunks)} chunks in {elapsed:.2f}s"
        )
        
        return len(chunks)
    
    def query(
        self,
        query_text: str,
        stream: bool = False
    ) -> Union[QueryResult, Iterator[str]]:
        """
        Query the RAG system.
        
        Args:
            query_text: User query
            stream: Whether to stream the response
            
        Returns:
            QueryResult or streaming iterator
        """
        start_time = time.time()
        rag_logger.info(f"Processing query: {query_text}")
        
        # Embed query
        rag_logger.debug("Embedding query...")
        query_embedding = self.embeddings.embed_query(query_text)
        
        # Retrieve relevant chunks
        rag_logger.debug("Retrieving relevant chunks...")
        retrieved_chunks = self.retrieval.retrieve(
            query_embedding,
            query_text
        )
        
        if not retrieved_chunks:
            rag_logger.warning("No relevant chunks found")
            empty_result = QueryResult(
                query=query_text,
                answer="I don't have enough information to answer that question.",
                retrieved_chunks=[],
                processing_time=time.time() - start_time
            )
            return empty_result
        
        rag_logger.info(f"Retrieved {len(retrieved_chunks)} chunks")
        
        # Rerank if enabled
        if self.config.reranking.get("enabled", False):
            rag_logger.debug("Reranking chunks...")
            retrieved_chunks = self.reranking.rerank(query_text, retrieved_chunks)
            rag_logger.info(f"Reranked to {len(retrieved_chunks)} chunks")
        
        # Generate response
        if stream:
            rag_logger.debug("Generating streaming response...")
            return self.generation.generate_stream(query_text, retrieved_chunks)
        else:
            rag_logger.debug("Generating response...")
            result = self.generation.generate(query_text, retrieved_chunks)
            result.processing_time = time.time() - start_time
            
            rag_logger.info(f"Query processed in {result.processing_time:.2f}s")
            return result
    
    def add_custom_loader(self, name: str, loader_class) -> None:
        """
        Add a custom document loader.
        
        Args:
            name: Loader name
            loader_class: Loader class (must inherit from BaseLoader)
        """
        self.ingestion.add_loader(name, loader_class)
    
    def clear_vector_store(self) -> None:
        """Clear all data from the vector store."""
        rag_logger.warning("Clearing vector store...")
        self.retrieval.clear()
        rag_logger.info("Vector store cleared")
    
    def get_config(self, key: str = None):
        """
        Get configuration value.
        
        Args:
            key: Configuration key (dot notation supported)
            
        Returns:
            Configuration value or entire config if key is None
        """
        if key:
            return self.config_manager.get(key)
        return self.config_manager.to_dict()
    
    def update_config(self, key: str, value) -> None:
        """
        Update configuration value.
        
        Args:
            key: Configuration key (dot notation supported)
            value: New value
        """
        self.config_manager.update(key, value)
        self.config = self.config_manager.config
        rag_logger.info(f"Updated configuration: {key} = {value}")
    
    def _load_source(
        self,
        source: Union[str, Path],
        recursive: bool
    ) -> List[Document]:
        """Load documents from a source."""
        source_path = Path(source)
        
        if source_path.is_file():
            return self.ingestion.load_file(source_path)
        elif source_path.is_dir():
            return self.ingestion.load_directory(source_path, recursive)
        else:
            raise ValueError(f"Invalid source: {source}")
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"RAGPipeline(\n"
            f"  ingestion={self.config.ingestion.get('loaders', [])},\n"
            f"  chunking={self.config.chunking.get('strategy')},\n"
            f"  embeddings={self.config.embeddings.get('provider')}/{self.config.embeddings.get('model')},\n"
            f"  vector_store={self.config.vector_store.get('type')},\n"
            f"  retrieval={self.config.retrieval.get('strategy')},\n"
            f"  generation={self.config.generation.get('llm', {}).get('provider')}/{self.config.generation.get('llm', {}).get('model')}\n"
            f")"
        )
