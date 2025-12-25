"""Embedding provider implementations using LangChain."""

import os
from typing import Dict, List

from langchain_cohere import CohereEmbeddings
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_openai import OpenAIEmbeddings

from rag_core.common.logger import rag_logger
from rag_core.common.utils import chunk_list
from rag_core.embeddings.base import BaseEmbedding


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI embedding provider using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize OpenAI embeddings using LangChain."""
        super().__init__(config)
        
        api_key = config.get("api_key") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found")
        
        self.embeddings = OpenAIEmbeddings(
            model=self.model,
            openai_api_key=api_key
        )
        self.batch_size = config.get("batch_size", 100)
        
        rag_logger.info(f"Initialized LangChain OpenAI embeddings: {self.model}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents using LangChain OpenAI."""
        try:
            # LangChain handles batching internally
            embeddings = self.embeddings.embed_documents(texts)
            return embeddings
        except Exception as e:
            rag_logger.error(f"Error embedding documents: {str(e)}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """Embed query using LangChain OpenAI."""
        try:
            embedding = self.embeddings.embed_query(text)
            return embedding
        except Exception as e:
            rag_logger.error(f"Error embedding query: {str(e)}")
            raise


class CohereEmbedding(BaseEmbedding):
    """Cohere embedding provider using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize Cohere embeddings using LangChain."""
        super().__init__(config)
        
        api_key = config.get("api_key") or os.getenv("COHERE_API_KEY")
        if not api_key:
            raise ValueError("Cohere API key not found")
        
        self.embeddings = CohereEmbeddings(
            model=self.model,
            cohere_api_key=api_key
        )
        self.batch_size = config.get("batch_size", 96)
        
        rag_logger.info(f"Initialized LangChain Cohere embeddings: {self.model}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents using LangChain Cohere."""
        try:
            embeddings = self.embeddings.embed_documents(texts)
            return embeddings
        except Exception as e:
            rag_logger.error(f"Error embedding documents: {str(e)}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """Embed query using LangChain Cohere."""
        try:
            embedding = self.embeddings.embed_query(text)
            return embedding
        except Exception as e:
            rag_logger.error(f"Error embedding query: {str(e)}")
            raise


class HuggingFaceEmbedding(BaseEmbedding):
    """HuggingFace embedding provider using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize HuggingFace embeddings using LangChain."""
        super().__init__(config)
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.model,
            encode_kwargs={'batch_size': config.get("batch_size", 32)}
        )
        
        rag_logger.info(f"Initialized LangChain HuggingFace embeddings: {self.model}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents using LangChain HuggingFace."""
        try:
            embeddings = self.embeddings.embed_documents(texts)
            return embeddings
        except Exception as e:
            rag_logger.error(f"Error embedding documents: {str(e)}")
            raise
    
    def embed_query(self, text: str) -> List[float]:
        """Embed query using LangChain HuggingFace."""
        try:
            embedding = self.embeddings.embed_query(text)
            return embedding
        except Exception as e:
            rag_logger.error(f"Error embedding query: {str(e)}")
            raise


class LocalEmbedding(BaseEmbedding):
    """Local embedding provider using LangChain HuggingFace."""
    
    def __init__(self, config: Dict):
        """Initialize local embeddings using LangChain."""
        super().__init__(config)
        
        # Default to a popular local model
        if not self.model:
            self.model = "sentence-transformers/all-MiniLM-L6-v2"
            config["model"] = self.model
        
        self.hf_embedding = HuggingFaceEmbedding(config)
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed documents using local model."""
        return self.hf_embedding.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """Embed query using local model."""
        return self.hf_embedding.embed_query(text)


class EmbeddingManager:
    """Manages embedding providers using LangChain."""
    
    PROVIDERS = {
        "openai": OpenAIEmbedding,
        "cohere": CohereEmbedding,
        "huggingface": HuggingFaceEmbedding,
        "local": LocalEmbedding,
    }
    
    def __init__(self, config: Dict):
        """
        Initialize embedding manager.
        
        Args:
            config: Embedding configuration
        """
        self.config = config
        provider_name = config.get("provider", "openai")
        
        if provider_name not in self.PROVIDERS:
            raise ValueError(f"Unknown embedding provider: {provider_name}")
        
        provider_class = self.PROVIDERS[provider_name]
        self.provider = provider_class(config)
        
        rag_logger.info(f"Initialized LangChain embedding provider: {provider_name}")
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed documents.
        
        Args:
            texts: List of texts
            
        Returns:
            List of embeddings
        """
        return self.provider.embed_documents(texts)
    
    def embed_query(self, text: str) -> List[float]:
        """
        Embed query.
        
        Args:
            text: Query text
            
        Returns:
            Query embedding
        """
        return self.provider.embed_query(text)
    
    def embed_chunks(self, chunks: List) -> List:
        """
        Embed chunks.
        
        Args:
            chunks: List of chunks
            
        Returns:
            Chunks with embeddings
        """
        return self.provider.embed_chunks(chunks)
