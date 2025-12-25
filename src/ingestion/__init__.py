"""Ingestion module initialization."""

from rag_core.ingestion.base import BaseLoader
from rag_core.ingestion.ingestion import DocumentIngestion
from rag_core.ingestion.loaders import (
    DOCXLoader,
    HTMLLoader,
    JSONLoader,
    MarkdownLoader,
    PDFLoader,
    TXTLoader,
)

__all__ = [
    "BaseLoader",
    "DocumentIngestion",
    "DOCXLoader",
    "HTMLLoader",
    "JSONLoader",
    "MarkdownLoader",
    "PDFLoader",
    "TXTLoader",
]
