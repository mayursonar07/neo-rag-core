"""LLM provider implementations using LangChain."""

import os
from typing import Dict, Iterator, Optional

from langchain_anthropic import ChatAnthropic
from langchain_community.llms import Ollama
from langchain_openai import ChatOpenAI

from rag_core.common.logger import rag_logger
from rag_core.generation.base import BaseLLM


class OpenAILLM(BaseLLM):
    """OpenAI LLM provider using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize OpenAI LLM using LangChain."""
        super().__init__(config)
        
        api_key = config.get("api_key") or os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key not found")
        
        self.llm = ChatOpenAI(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            openai_api_key=api_key
        )
        
        rag_logger.info(f"Initialized LangChain OpenAI LLM: {self.model}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate response using LangChain OpenAI."""
        try:
            messages = []
            
            if system_prompt:
                messages.append(("system", system_prompt))
            
            messages.append(("human", prompt))
            
            response = self.llm.invoke(messages)
            return response.content
            
        except Exception as e:
            rag_logger.error(f"Error generating with OpenAI: {str(e)}")
            raise
    
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        """Generate response with streaming using LangChain."""
        try:
            messages = []
            
            if system_prompt:
                messages.append(("system", system_prompt))
            
            messages.append(("human", prompt))
            
            for chunk in self.llm.stream(messages):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            rag_logger.error(f"Error streaming with OpenAI: {str(e)}")
            raise


class AnthropicLLM(BaseLLM):
    """Anthropic Claude LLM provider using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize Anthropic LLM using LangChain."""
        super().__init__(config)
        
        api_key = config.get("api_key") or os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("Anthropic API key not found")
        
        self.llm = ChatAnthropic(
            model=self.model,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            anthropic_api_key=api_key
        )
        
        rag_logger.info(f"Initialized LangChain Anthropic LLM: {self.model}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate response using LangChain Anthropic."""
        try:
            messages = []
            
            if system_prompt:
                messages.append(("system", system_prompt))
            
            messages.append(("human", prompt))
            
            response = self.llm.invoke(messages)
            return response.content
            
        except Exception as e:
            rag_logger.error(f"Error generating with Anthropic: {str(e)}")
            raise
    
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        """Generate response with streaming using LangChain."""
        try:
            messages = []
            
            if system_prompt:
                messages.append(("system", system_prompt))
            
            messages.append(("human", prompt))
            
            for chunk in self.llm.stream(messages):
                if chunk.content:
                    yield chunk.content
                    
        except Exception as e:
            rag_logger.error(f"Error streaming with Anthropic: {str(e)}")
            raise


class OllamaLLM(BaseLLM):
    """Ollama local LLM provider using LangChain."""
    
    def __init__(self, config: Dict):
        """Initialize Ollama LLM using LangChain."""
        super().__init__(config)
        
        base_url = config.get("base_url") or os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        
        self.llm = Ollama(
            model=self.model,
            base_url=base_url,
            temperature=self.temperature
        )
        
        rag_logger.info(f"Initialized LangChain Ollama LLM: {self.model}")
    
    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> str:
        """Generate response using LangChain Ollama."""
        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            response = self.llm.invoke(full_prompt)
            return response
            
        except Exception as e:
            rag_logger.error(f"Error generating with Ollama: {str(e)}")
            raise
    
    def generate_stream(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        **kwargs
    ) -> Iterator[str]:
        """Generate response with streaming using LangChain."""
        try:
            full_prompt = prompt
            if system_prompt:
                full_prompt = f"{system_prompt}\n\n{prompt}"
            
            for chunk in self.llm.stream(full_prompt):
                yield chunk
                    
        except Exception as e:
            rag_logger.error(f"Error streaming with Ollama: {str(e)}")
            raise
