"""Retrieval strategies and manager."""

from typing import Dict, List, Optional

import numpy as np

from rag_core.common.logger import rag_logger
from rag_core.common.models import Chunk, RetrievalResult
from rag_core.retrieval.base import BaseVectorStore
from rag_core.retrieval.vector_stores import FAISSVectorStore, ChromaVectorStore


class RetrievalManager:
    """Manages retrieval strategies and vector stores."""
    
    VECTOR_STORES = {
        "faiss": FAISSVectorStore,
        "chroma": ChromaVectorStore,
    }
    
    def __init__(self, vector_store_config: Dict, retrieval_config: Dict, embedding_dims: int = 1536):
        """
        Initialize retrieval manager.
        
        Args:
            vector_store_config: Vector store configuration
            retrieval_config: Retrieval configuration
            embedding_dims: Embedding dimensions
        """
        self.retrieval_config = retrieval_config
        self.strategy = retrieval_config.get("strategy", "semantic")
        
        # Add dimensions to vector store config
        vector_store_config["dimensions"] = embedding_dims
        
        # Initialize vector store
        store_type = vector_store_config.get("type", "faiss")
        if store_type not in self.VECTOR_STORES:
            raise ValueError(f"Unknown vector store type: {store_type}")
        
        vector_store_class = self.VECTOR_STORES[store_type]
        self.vector_store = vector_store_class(vector_store_config)
        
        rag_logger.info(f"Initialized retrieval with strategy: {self.strategy}")
    
    def set_embedding_function(self, embedding_provider):
        """
        Set the embedding function for LangChain vector stores.
        
        Args:
            embedding_provider: LangChain embedding provider instance
        """
        if hasattr(self.vector_store, 'set_embedding_function'):
            self.vector_store.set_embedding_function(embedding_provider)
            rag_logger.info("Set embedding function for vector store")
    
    def add_chunks(self, chunks: List[Chunk]) -> None:
        """
        Add chunks to vector store.
        
        Args:
            chunks: List of chunks with embeddings
        """
        self.vector_store.add_chunks(chunks)
    
    def retrieve(
        self,
        query_embedding: List[float],
        query_text: Optional[str] = None
    ) -> List[RetrievalResult]:
        """
        Retrieve relevant chunks.
        
        Args:
            query_embedding: Query embedding
            query_text: Original query text (for hybrid search)
            
        Returns:
            List of retrieval results
        """
        top_k = self.retrieval_config.get("top_k", 5)
        score_threshold = self.retrieval_config.get("score_threshold", 0.0)
        
        if self.strategy == "semantic":
            return self._semantic_search(query_embedding, top_k, score_threshold)
        
        elif self.strategy == "mmr":
            return self._mmr_search(query_embedding, top_k, score_threshold)
        
        elif self.strategy == "hybrid":
            if query_text is None:
                rag_logger.warning("Hybrid search requires query text, falling back to semantic")
                return self._semantic_search(query_embedding, top_k, score_threshold)
            return self._hybrid_search(query_embedding, query_text, top_k, score_threshold)
        
        else:
            rag_logger.warning(f"Unknown strategy: {self.strategy}, using semantic")
            return self._semantic_search(query_embedding, top_k, score_threshold)
    
    def _semantic_search(
        self,
        query_embedding: List[float],
        top_k: int,
        score_threshold: float
    ) -> List[RetrievalResult]:
        """Perform semantic search."""
        return self.vector_store.search(query_embedding, top_k, score_threshold)
    
    def _mmr_search(
        self,
        query_embedding: List[float],
        top_k: int,
        score_threshold: float
    ) -> List[RetrievalResult]:
        """
        Perform Maximal Marginal Relevance (MMR) search.
        
        MMR balances relevance and diversity.
        """
        mmr_config = self.retrieval_config.get("mmr", {})
        lambda_mult = mmr_config.get("lambda_mult", 0.5)
        fetch_k = mmr_config.get("fetch_k", 20)
        
        # Fetch more results than needed
        initial_results = self.vector_store.search(
            query_embedding,
            top_k=fetch_k,
            score_threshold=score_threshold
        )
        
        if not initial_results:
            return []
        
        # Apply MMR
        selected_results = []
        remaining_results = initial_results.copy()
        
        # Select first result (highest relevance)
        selected_results.append(remaining_results.pop(0))
        
        # Select remaining results balancing relevance and diversity
        while len(selected_results) < top_k and remaining_results:
            best_score = float('-inf')
            best_idx = 0
            
            for idx, candidate in enumerate(remaining_results):
                # Relevance to query
                relevance = candidate.score
                
                # Maximum similarity to already selected results
                max_similarity = max([
                    self._cosine_similarity(
                        candidate.chunk.embedding,
                        selected.chunk.embedding
                    )
                    for selected in selected_results
                ])
                
                # MMR score
                mmr_score = lambda_mult * relevance - (1 - lambda_mult) * max_similarity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            
            selected_results.append(remaining_results.pop(best_idx))
        
        # Update ranks
        for idx, result in enumerate(selected_results):
            result.rank = idx
        
        return selected_results
    
    def _hybrid_search(
        self,
        query_embedding: List[float],
        query_text: str,
        top_k: int,
        score_threshold: float
    ) -> List[RetrievalResult]:
        """
        Perform hybrid search (semantic + keyword).
        
        Note: This is a simple implementation. For production,
        consider using specialized hybrid search engines.
        """
        # Semantic search
        semantic_results = self.vector_store.search(
            query_embedding,
            top_k=top_k * 2,  # Fetch more for merging
            score_threshold=score_threshold
        )
        
        # Simple keyword matching (can be enhanced with BM25)
        keyword_results = self._keyword_search(query_text, semantic_results)
        
        # Merge results
        hybrid_config = self.retrieval_config.get("hybrid", {})
        semantic_weight = hybrid_config.get("semantic_weight", 0.7)
        keyword_weight = hybrid_config.get("keyword_weight", 0.3)
        
        # Combine scores
        chunk_scores = {}
        for result in semantic_results:
            chunk_id = result.chunk.chunk_id
            chunk_scores[chunk_id] = {
                "chunk": result.chunk,
                "semantic": result.score,
                "keyword": 0.0
            }
        
        for result in keyword_results:
            chunk_id = result.chunk.chunk_id
            if chunk_id in chunk_scores:
                chunk_scores[chunk_id]["keyword"] = result.score
        
        # Calculate hybrid scores
        final_results = []
        for chunk_id, scores in chunk_scores.items():
            hybrid_score = (
                semantic_weight * scores["semantic"] +
                keyword_weight * scores["keyword"]
            )
            
            result = RetrievalResult(
                chunk=scores["chunk"],
                score=hybrid_score,
                rank=0
            )
            final_results.append(result)
        
        # Sort by score
        final_results.sort(key=lambda x: x.score, reverse=True)
        
        # Update ranks and limit
        final_results = final_results[:top_k]
        for idx, result in enumerate(final_results):
            result.rank = idx
        
        return final_results
    
    def _keyword_search(
        self,
        query_text: str,
        candidates: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """Simple keyword search."""
        query_terms = set(query_text.lower().split())
        
        results = []
        for candidate in candidates:
            content_terms = set(candidate.chunk.content.lower().split())
            
            # Calculate overlap
            overlap = len(query_terms.intersection(content_terms))
            score = overlap / len(query_terms) if query_terms else 0.0
            
            result = RetrievalResult(
                chunk=candidate.chunk,
                score=score,
                rank=0
            )
            results.append(result)
        
        results.sort(key=lambda x: x.score, reverse=True)
        return results
    
    @staticmethod
    def _cosine_similarity(vec1: List[float], vec2: List[float]) -> float:
        """Calculate cosine similarity between two vectors."""
        if vec1 is None or vec2 is None:
            return 0.0
        
        v1 = np.array(vec1)
        v2 = np.array(vec2)
        
        dot_product = np.dot(v1, v2)
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
    def persist(self) -> None:
        """Persist vector store."""
        self.vector_store.persist()
    
    def clear(self) -> None:
        """Clear vector store."""
        self.vector_store.clear()
