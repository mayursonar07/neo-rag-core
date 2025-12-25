"""Reranking module for improving retrieval results."""

import os
from typing import Dict, List

from sentence_transformers import CrossEncoder

from rag_core.common.logger import rag_logger
from rag_core.common.models import RetrievalResult


class Reranker:
    """Reranks retrieval results using cross-encoders or other models."""
    
    def __init__(self, config: Dict):
        """
        Initialize reranker.
        
        Args:
            config: Reranking configuration
        """
        self.config = config
        self.enabled = config.get("enabled", False)
        
        if not self.enabled:
            self.model = None
            return
        
        self.provider = config.get("provider", "huggingface")
        self.model_name = config.get("model", "cross-encoder/ms-marco-MiniLM-L-12-v2")
        self.top_n = config.get("top_n", 3)
        
        if self.provider == "huggingface":
            self.model = CrossEncoder(self.model_name)
            rag_logger.info(f"Initialized reranker: {self.model_name}")
        elif self.provider == "cohere":
            try:
                import cohere
                api_key = config.get("api_key") or os.getenv("COHERE_API_KEY")
                if not api_key:
                    raise ValueError("Cohere API key not found")
                self.model = cohere.Client(api_key)
                rag_logger.info("Initialized Cohere reranker")
            except ImportError:
                raise ImportError("cohere not installed. Install with: pip install cohere")
        else:
            raise ValueError(f"Unknown reranking provider: {self.provider}")
    
    def rerank(
        self,
        query: str,
        results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        Rerank retrieval results.
        
        Args:
            query: Query text
            results: Initial retrieval results
            
        Returns:
            Reranked results
        """
        if not self.enabled or not results:
            return results
        
        if self.provider == "huggingface":
            return self._rerank_with_cross_encoder(query, results)
        elif self.provider == "cohere":
            return self._rerank_with_cohere(query, results)
        
        return results
    
    def _rerank_with_cross_encoder(
        self,
        query: str,
        results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """Rerank using cross-encoder."""
        # Prepare pairs for scoring
        pairs = [[query, result.chunk.content] for result in results]
        
        # Get scores
        scores = self.model.predict(pairs)
        
        # Update results with rerank scores
        for result, score in zip(results, scores):
            result.rerank_score = float(score)
        
        # Sort by rerank score
        results.sort(key=lambda x: x.rerank_score or 0, reverse=True)
        
        # Apply filters
        min_score = self.config.get("filters", {}).get("min_score", 0.0)
        results = [r for r in results if (r.rerank_score or 0) >= min_score]
        
        # Limit to top_n
        results = results[:self.top_n]
        
        # Update ranks
        for idx, result in enumerate(results):
            result.rank = idx
        
        rag_logger.info(f"Reranked {len(results)} results")
        return results
    
    def _rerank_with_cohere(
        self,
        query: str,
        results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """Rerank using Cohere."""
        documents = [result.chunk.content for result in results]
        
        # Call Cohere rerank API
        response = self.model.rerank(
            query=query,
            documents=documents,
            top_n=self.top_n,
            model=self.model_name or "rerank-english-v2.0"
        )
        
        # Map scores back to results
        reranked_results = []
        for rerank_result in response.results:
            original_result = results[rerank_result.index]
            original_result.rerank_score = rerank_result.relevance_score
            original_result.rank = len(reranked_results)
            reranked_results.append(original_result)
        
        rag_logger.info(f"Reranked {len(reranked_results)} results with Cohere")
        return reranked_results


class RerankingManager:
    """Manages reranking operations."""
    
    def __init__(self, config: Dict):
        """
        Initialize reranking manager.
        
        Args:
            config: Reranking configuration
        """
        self.reranker = Reranker(config)
    
    def rerank(
        self,
        query: str,
        results: List[RetrievalResult]
    ) -> List[RetrievalResult]:
        """
        Rerank results.
        
        Args:
            query: Query text
            results: Retrieval results
            
        Returns:
            Reranked results
        """
        return self.reranker.rerank(query, results)
