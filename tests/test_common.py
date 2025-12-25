"""Test common models and utilities."""

import pytest

from rag_core.common.models import Chunk, Document, DocumentType
from rag_core.common.utils import (
    chunk_list,
    clean_whitespace,
    generate_hash,
    parse_file_size,
    sanitize_text,
)


def test_document_creation():
    """Test Document model creation."""
    doc = Document(
        content="Test content",
        metadata={"key": "value"},
        source="test.txt",
        doc_type=DocumentType.TXT
    )
    
    assert doc.content == "Test content"
    assert doc.metadata["key"] == "value"
    assert doc.doc_id is not None
    assert doc.source == "test.txt"


def test_chunk_creation():
    """Test Chunk model creation."""
    chunk = Chunk(
        content="Test chunk",
        metadata={"key": "value"},
        doc_id="doc_123",
        chunk_index=0
    )
    
    assert chunk.content == "Test chunk"
    assert chunk.chunk_id is not None
    assert chunk.doc_id == "doc_123"
    assert chunk.chunk_index == 0


def test_sanitize_text():
    """Test text sanitization."""
    text = "Hello  \t\n  World  "
    sanitized = sanitize_text(text)
    assert sanitized == "Hello World"


def test_clean_whitespace():
    """Test whitespace cleaning."""
    text = "Line 1\n\n\n\nLine 2"
    cleaned = clean_whitespace(text)
    assert "\n\n\n" not in cleaned


def test_generate_hash():
    """Test hash generation."""
    text = "Test content"
    hash1 = generate_hash(text)
    hash2 = generate_hash(text)
    
    assert hash1 == hash2
    assert len(hash1) == 12


def test_chunk_list():
    """Test list chunking."""
    items = list(range(10))
    chunks = chunk_list(items, 3)
    
    assert len(chunks) == 4
    assert chunks[0] == [0, 1, 2]
    assert chunks[-1] == [9]


def test_parse_file_size():
    """Test file size parsing."""
    assert parse_file_size("10 MB") == 10 * 1024 * 1024
    assert parse_file_size("1 GB") == 1024 * 1024 * 1024
    assert parse_file_size("100 KB") == 100 * 1024
