"""Text chunking strategies using LangChain."""

from typing import Dict, List

from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
    TokenTextSplitter,
)

from rag_core.common.logger import rag_logger
from rag_core.common.models import Chunk, Document
from rag_core.chunking.base import BaseChunker


class FixedSizeChunker(BaseChunker):
    """Fixed-size chunking with overlap using LangChain."""
    
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document into fixed-size pieces using LangChain CharacterTextSplitter."""
        chunk_size = self.config.get("chunk_size", 512)
        overlap = self.config.get("overlap", 50)
        
        # Use LangChain's CharacterTextSplitter
        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separator=" ",
            length_function=len
        )
        
        texts = text_splitter.split_text(document.content)
        
        chunks = []
        for chunk_index, chunk_text in enumerate(texts):
            if chunk_text.strip():
                chunk = Chunk(
                    content=chunk_text.strip(),
                    metadata={
                        **document.metadata,
                        "chunk_strategy": "fixed_size_langchain",
                        "chunk_size": chunk_size,
                        "overlap": overlap
                    },
                    doc_id=document.doc_id,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
        
        return chunks


class SemanticChunker(BaseChunker):
    """Semantic chunking using LangChain RecursiveCharacterTextSplitter."""
    
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document at semantic boundaries using LangChain."""
        chunk_size = self.config.get("chunk_size", 512)
        overlap = self.config.get("overlap", 50)
        separators = self.config.get("separators", ["\n\n", "\n", ". ", " ", ""])
        
        # Use LangChain's RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=separators,
            length_function=len
        )
        
        texts = text_splitter.split_text(document.content)
        
        chunks = []
        for chunk_index, chunk_text in enumerate(texts):
            if chunk_text.strip():
                chunk = Chunk(
                    content=chunk_text.strip(),
                    metadata={
                        **document.metadata,
                        "chunk_strategy": "semantic_langchain",
                        "chunk_size": chunk_size,
                        "separators": separators
                    },
                    doc_id=document.doc_id,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
        
        return chunks


class RecursiveChunker(BaseChunker):
    """Recursive chunking using LangChain RecursiveCharacterTextSplitter."""
    
    def chunk(self, document: Document) -> List[Chunk]:
        """Recursively chunk document using LangChain."""
        chunk_size = self.config.get("chunk_size", 512)
        overlap = self.config.get("overlap", 50)
        separators = self.config.get("separators", ["\n\n", "\n", ". ", " ", ""])
        
        # Use LangChain's RecursiveCharacterTextSplitter
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            separators=separators,
            length_function=len,
            is_separator_regex=False
        )
        
        texts = text_splitter.split_text(document.content)
        
        chunks = []
        for chunk_index, chunk_text in enumerate(texts):
            if chunk_text.strip():
                chunk = Chunk(
                    content=chunk_text.strip(),
                    metadata={
                        **document.metadata,
                        "chunk_strategy": "recursive_langchain",
                        "chunk_size": chunk_size,
                        "separators": separators
                    },
                    doc_id=document.doc_id,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
        
        return chunks


class TokenChunker(BaseChunker):
    """Token-based chunking using LangChain TokenTextSplitter."""
    
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document by tokens using LangChain TokenTextSplitter."""
        chunk_size = self.config.get("chunk_size", 512)
        overlap = self.config.get("overlap", 50)
        
        # Use LangChain's TokenTextSplitter
        text_splitter = TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=overlap
        )
        
        texts = text_splitter.split_text(document.content)
        
        chunks = []
        for chunk_index, chunk_text in enumerate(texts):
            if chunk_text.strip():
                chunk = Chunk(
                    content=chunk_text.strip(),
                    metadata={
                        **document.metadata,
                        "chunk_strategy": "token_langchain",
                        "chunk_size": chunk_size,
                        "overlap": overlap
                    },
                    doc_id=document.doc_id,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
        
        return chunks


class SlidingWindowChunker(BaseChunker):
    """Sliding window chunking using LangChain."""
    
    def chunk(self, document: Document) -> List[Chunk]:
        """Chunk document with sliding window using LangChain CharacterTextSplitter."""
        chunk_size = self.config.get("chunk_size", 512)
        stride = self.config.get("overlap", 256)  # Use overlap as stride
        
        # Use LangChain's CharacterTextSplitter with custom overlap
        text_splitter = CharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_size - stride if stride < chunk_size else 0,
            separator=" ",
            length_function=len
        )
        
        texts = text_splitter.split_text(document.content)
        
        chunks = []
        for chunk_index, chunk_text in enumerate(texts):
            if chunk_text.strip():
                chunk = Chunk(
                    content=chunk_text.strip(),
                    metadata={
                        **document.metadata,
                        "chunk_strategy": "sliding_window_langchain",
                        "chunk_size": chunk_size,
                        "stride": stride
                    },
                    doc_id=document.doc_id,
                    chunk_index=chunk_index
                )
                chunks.append(chunk)
        
        return chunks


class ChunkingManager:
    """Manages chunking strategies using LangChain."""
    
    STRATEGIES = {
        "fixed": FixedSizeChunker,
        "semantic": SemanticChunker,
        "recursive": RecursiveChunker,
        "token": TokenChunker,
        "sliding_window": SlidingWindowChunker,
    }
    
    def __init__(self, config: Dict):
        """
        Initialize chunking manager.
        
        Args:
            config: Chunking configuration
        """
        self.config = config
        strategy_name = config.get("strategy", "semantic")
        
        if strategy_name not in self.STRATEGIES:
            raise ValueError(f"Unknown chunking strategy: {strategy_name}")
        
        chunker_class = self.STRATEGIES[strategy_name]
        params = config.get("params", {})
        
        self.chunker = chunker_class({**params, **config})
        
        rag_logger.info(f"Initialized LangChain chunking strategy: {strategy_name}")
    
    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        """
        Chunk multiple documents.
        
        Args:
            documents: List of documents
            
        Returns:
            List of all chunks
        """
        all_chunks = []
        
        for document in documents:
            try:
                chunks = self.chunker.chunk(document)
                all_chunks.extend(chunks)
            except Exception as e:
                rag_logger.error(f"Error chunking document {document.doc_id}: {str(e)}")
                continue
        
        rag_logger.info(f"Created {len(all_chunks)} chunks from {len(documents)} documents using LangChain")
        return all_chunks
    
    def chunk_document(self, document: Document) -> List[Chunk]:
        """
        Chunk a single document.
        
        Args:
            document: Document to chunk
            
        Returns:
            List of chunks
        """
        return self.chunker.chunk(document)
