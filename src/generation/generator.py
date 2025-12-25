"""Generation manager for RAG responses."""

from pathlib import Path
from typing import Dict, Iterator, List, Optional

from rag_core.common.logger import rag_logger
from rag_core.common.models import QueryResult, RetrievalResult
from rag_core.generation.base import BaseLLM
from rag_core.generation.providers import AnthropicLLM, OllamaLLM, OpenAILLM


class GenerationManager:
    """Manages LLM generation for RAG."""
    
    PROVIDERS = {
        "openai": OpenAILLM,
        "anthropic": AnthropicLLM,
        "ollama": OllamaLLM,
    }
    
    def __init__(self, config: Dict):
        """
        Initialize generation manager.
        
        Args:
            config: Generation configuration
        """
        self.config = config
        llm_config = config.get("llm", {})
        
        provider_name = llm_config.get("provider", "openai")
        if provider_name not in self.PROVIDERS:
            raise ValueError(f"Unknown LLM provider: {provider_name}")
        
        provider_class = self.PROVIDERS[provider_name]
        self.llm = provider_class(llm_config)
        
        # Load prompts
        self.prompts = config.get("prompts", {})
        self.system_prompt = self._load_prompt(self.prompts.get("system"))
        self.user_template = self._load_prompt(self.prompts.get("user_template"))
        
        # Response config
        self.response_config = config.get("response", {})
        self.include_sources = self.prompts.get("include_sources", True)
        
        rag_logger.info(f"Initialized generation with provider: {provider_name}")
    
    def generate(
        self,
        query: str,
        retrieved_chunks: List[RetrievalResult]
    ) -> QueryResult:
        """
        Generate response for query.
        
        Args:
            query: User query
            retrieved_chunks: Retrieved chunks
            
        Returns:
            Query result with answer
        """
        # Build context from chunks
        context = self._build_context(retrieved_chunks)
        
        # Build prompt
        user_prompt = self._build_user_prompt(query, context)
        
        # Generate response
        try:
            answer = self.llm.generate(
                prompt=user_prompt,
                system_prompt=self.system_prompt
            )
            
            # Extract sources
            sources = None
            if self.include_sources:
                sources = self._extract_sources(retrieved_chunks)
            
            result = QueryResult(
                query=query,
                answer=answer,
                retrieved_chunks=retrieved_chunks,
                sources=sources,
                metadata={
                    "model": self.llm.model,
                    "num_chunks": len(retrieved_chunks)
                }
            )
            
            return result
            
        except Exception as e:
            rag_logger.error(f"Error generating response: {str(e)}")
            raise
    
    def generate_stream(
        self,
        query: str,
        retrieved_chunks: List[RetrievalResult]
    ) -> Iterator[str]:
        """
        Generate streaming response.
        
        Args:
            query: User query
            retrieved_chunks: Retrieved chunks
            
        Yields:
            Response chunks
        """
        # Build context from chunks
        context = self._build_context(retrieved_chunks)
        
        # Build prompt
        user_prompt = self._build_user_prompt(query, context)
        
        # Generate streaming response
        try:
            for chunk in self.llm.generate_stream(
                prompt=user_prompt,
                system_prompt=self.system_prompt
            ):
                yield chunk
                
        except Exception as e:
            rag_logger.error(f"Error streaming response: {str(e)}")
            raise
    
    def _build_context(self, retrieved_chunks: List[RetrievalResult]) -> str:
        """Build context from retrieved chunks."""
        context_parts = []
        
        for idx, result in enumerate(retrieved_chunks, 1):
            chunk_text = result.chunk.content
            
            # Add source information if available
            source = result.chunk.metadata.get("file_name", f"Source {idx}")
            context_parts.append(f"[{source}]\n{chunk_text}")
        
        return "\n\n".join(context_parts)
    
    def _build_user_prompt(self, query: str, context: str) -> str:
        """Build user prompt from template."""
        if self.user_template:
            # Use template
            prompt = self.user_template.format(
                query=query,
                question=query,  # Alias
                context=context
            )
        else:
            # Default template
            prompt = f"""Context:
{context}

Question: {query}

Answer:"""
        
        return prompt
    
    def _load_prompt(self, prompt_value: Optional[str]) -> Optional[str]:
        """Load prompt from string or file."""
        if not prompt_value:
            return None
        
        # Check if it's a file path
        prompt_path = Path(prompt_value)
        if prompt_path.exists() and prompt_path.is_file():
            with open(prompt_path, "r", encoding="utf-8") as f:
                return f.read()
        
        # Return as-is (it's a direct prompt string)
        return prompt_value
    
    def _extract_sources(self, retrieved_chunks: List[RetrievalResult]) -> List[str]:
        """Extract unique sources from chunks."""
        sources = set()
        
        for result in retrieved_chunks:
            # Try different metadata fields
            source = (
                result.chunk.metadata.get("file_name") or
                result.chunk.metadata.get("source") or
                result.chunk.metadata.get("file_path")
            )
            
            if source:
                sources.add(source)
        
        return sorted(list(sources))
