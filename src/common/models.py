"""Common data models used across the RAG-Core library."""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
from enum import Enum


class DocumentType(Enum):
    """Supported document types."""
    PDF = "pdf"
    DOCX = "docx"
    TXT = "txt"
    HTML = "html"
    MARKDOWN = "markdown"
    CSV = "csv"
    JSON = "json"


@dataclass
class Document:
    """Represents a document with content and metadata."""
    
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doc_id: Optional[str] = None
    source: Optional[str] = None
    doc_type: Optional[DocumentType] = None
    created_at: datetime = field(default_factory=datetime.now)
    
    def __post_init__(self):
        """Generate doc_id if not provided."""
        if self.doc_id is None:
            import hashlib
            content_hash = hashlib.md5(self.content.encode()).hexdigest()
            self.doc_id = f"doc_{content_hash[:12]}"


@dataclass
class Chunk:
    """Represents a chunk of text with metadata."""
    
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    chunk_id: Optional[str] = None
    doc_id: Optional[str] = None
    chunk_index: int = 0
    embedding: Optional[List[float]] = None
    
    def __post_init__(self):
        """Generate chunk_id if not provided."""
        if self.chunk_id is None:
            import hashlib
            content_hash = hashlib.md5(self.content.encode()).hexdigest()
            self.chunk_id = f"chunk_{content_hash[:12]}"


@dataclass
class RetrievalResult:
    """Represents a retrieval result with score."""
    
    chunk: Chunk
    score: float
    rank: int = 0
    rerank_score: Optional[float] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.chunk.content,
            "metadata": self.chunk.metadata,
            "score": self.score,
            "rank": self.rank,
            "rerank_score": self.rerank_score,
            "chunk_id": self.chunk.chunk_id,
            "doc_id": self.chunk.doc_id
        }


@dataclass
class QueryResult:
    """Represents the final query result."""
    
    query: str
    answer: str
    retrieved_chunks: List[RetrievalResult]
    metadata: Dict[str, Any] = field(default_factory=dict)
    sources: Optional[List[str]] = None
    processing_time: float = 0.0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "query": self.query,
            "answer": self.answer,
            "retrieved_chunks": [r.to_dict() for r in self.retrieved_chunks],
            "metadata": self.metadata,
            "sources": self.sources,
            "processing_time": self.processing_time
        }


@dataclass
class EmbeddingResult:
    """Represents an embedding result."""
    
    text: str
    embedding: List[float]
    model: str
    dimensions: int
    
    def __post_init__(self):
        """Validate dimensions."""
        if len(self.embedding) != self.dimensions:
            raise ValueError(f"Embedding dimensions mismatch: expected {self.dimensions}, got {len(self.embedding)}")
