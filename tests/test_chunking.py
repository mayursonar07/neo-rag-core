"""Test chunking strategies."""

import pytest

from rag_core.chunking import (
    ChunkingManager,
    FixedSizeChunker,
    RecursiveChunker,
    SemanticChunker,
)
from rag_core.common.models import Document


@pytest.fixture
def sample_document():
    """Create a sample document for testing."""
    content = """This is the first paragraph.
It has multiple sentences.

This is the second paragraph.
It also has multiple sentences.

This is the third paragraph."""
    
    return Document(
        content=content,
        metadata={"test": "data"}
    )


def test_fixed_size_chunker(sample_document):
    """Test fixed-size chunking."""
    config = {
        "chunk_size": 50,
        "overlap": 10
    }
    
    chunker = FixedSizeChunker(config)
    chunks = chunker.chunk(sample_document)
    
    assert len(chunks) > 0
    assert all(len(c.content) <= 60 for c in chunks)  # Allow some variation
    assert all(c.doc_id == sample_document.doc_id for c in chunks)


def test_semantic_chunker(sample_document):
    """Test semantic chunking."""
    config = {
        "chunk_size": 100,
        "overlap": 20,
        "separators": ["\n\n", "\n", ". "]
    }
    
    chunker = SemanticChunker(config)
    chunks = chunker.chunk(sample_document)
    
    assert len(chunks) > 0
    assert all(c.doc_id == sample_document.doc_id for c in chunks)


def test_recursive_chunker(sample_document):
    """Test recursive chunking."""
    config = {
        "chunk_size": 80,
        "separators": ["\n\n", "\n", ". "]
    }
    
    chunker = RecursiveChunker(config)
    chunks = chunker.chunk(sample_document)
    
    assert len(chunks) > 0
    assert all(c.doc_id == sample_document.doc_id for c in chunks)


def test_chunking_manager(sample_document):
    """Test chunking manager."""
    config = {
        "strategy": "semantic",
        "params": {
            "chunk_size": 100,
            "overlap": 20
        }
    }
    
    manager = ChunkingManager(config)
    chunks = manager.chunk_document(sample_document)
    
    assert len(chunks) > 0
    assert all(isinstance(c.chunk_id, str) for c in chunks)
