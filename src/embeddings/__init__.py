"""Embeddings module initialization."""

from rag_core.embeddings.base import BaseEmbedding
from rag_core.embeddings.providers import (
    CohereEmbedding,
    EmbeddingManager,
    HuggingFaceEmbedding,
    LocalEmbedding,
    OpenAIEmbedding,
)

__all__ = [
    "BaseEmbedding",
    "CohereEmbedding",
    "EmbeddingManager",
    "HuggingFaceEmbedding",
    "LocalEmbedding",
    "OpenAIEmbedding",
]
