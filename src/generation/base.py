"""Base LLM interface."""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional

from rag_core.common.models import RetrievalResult


class BaseLLM(ABC):
    """Base class for LLM providers."""
    
    def __init__(self, config: Dict):
        """
        Initialize LLM provider.
        
        Args:
            config: LLM configuration
        """
        self.config = config
        self.model = config.get("model", "")
        self.temperature = config.get("temperature", 0.7)
        self.max_tokens = config.get("max_tokens", 1000)
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """
        Generate response from prompt.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            **kwargs: Additional generation parameters
            
        Returns:
            Generated text
        """
        pass
    
    @abstractmethod
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ):
        """
        Generate response with streaming.
        
        Args:
            prompt: User prompt
            system_prompt: System prompt
            **kwargs: Additional generation parameters
            
        Yields:
            Generated text chunks
        """
        pass
