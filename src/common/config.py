"""Configuration management for RAG-Core."""

import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class Config(BaseModel):
    """Main configuration class."""
    
    ingestion: Dict[str, Any] = Field(default_factory=dict)
    chunking: Dict[str, Any] = Field(default_factory=dict)
    embeddings: Dict[str, Any] = Field(default_factory=dict)
    vector_store: Dict[str, Any] = Field(default_factory=dict)
    retrieval: Dict[str, Any] = Field(default_factory=dict)
    query_processing: Dict[str, Any] = Field(default_factory=dict)
    reranking: Dict[str, Any] = Field(default_factory=dict)
    generation: Dict[str, Any] = Field(default_factory=dict)
    evaluation: Dict[str, Any] = Field(default_factory=dict)
    logging: Dict[str, Any] = Field(default_factory=dict)
    performance: Dict[str, Any] = Field(default_factory=dict)
    security: Dict[str, Any] = Field(default_factory=dict)
    
    class Config:
        """Pydantic configuration."""
        extra = "allow"


class ConfigManager:
    """Manages configuration loading and merging."""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        # Load environment variables
        load_dotenv()
        
        # Load configuration
        self.config = self._load_config(config_path)
        
    def _load_config(self, config_path: Optional[str] = None) -> Config:
        """
        Load configuration from file.
        
        Args:
            config_path: Path to configuration file
            
        Returns:
            Config object
        """
        if config_path is None:
            # Use default config
            config_path = Path(__file__).parent.parent.parent / "config" / "default.yaml"
        
        config_file = Path(config_path)
        
        if not config_file.exists():
            raise FileNotFoundError(f"Configuration file not found: {config_file}")
        
        with open(config_file, "r", encoding="utf-8") as f:
            config_dict = yaml.safe_load(f)
        
        # Merge with environment variables
        config_dict = self._merge_env_vars(config_dict)
        
        return Config(**config_dict)
    
    def _merge_env_vars(self, config_dict: Dict[str, Any]) -> Dict[str, Any]:
        """
        Merge environment variables into configuration.
        
        Args:
            config_dict: Configuration dictionary
            
        Returns:
            Merged configuration dictionary
        """
        # API keys
        if "embeddings" in config_dict:
            provider = config_dict["embeddings"].get("provider", "").upper()
            env_key = f"{provider}_API_KEY"
            if env_key in os.environ:
                config_dict["embeddings"]["api_key"] = os.environ[env_key]
        
        if "generation" in config_dict and "llm" in config_dict["generation"]:
            provider = config_dict["generation"]["llm"].get("provider", "").upper()
            env_key = f"{provider}_API_KEY"
            if env_key in os.environ:
                config_dict["generation"]["llm"]["api_key"] = os.environ[env_key]
        
        # Vector store configurations
        if "vector_store" in config_dict:
            store_type = config_dict["vector_store"].get("type", "").upper()
            
            # Pinecone
            if store_type == "PINECONE":
                if "PINECONE_API_KEY" in os.environ:
                    config_dict["vector_store"]["api_key"] = os.environ["PINECONE_API_KEY"]
                if "PINECONE_ENVIRONMENT" in os.environ:
                    config_dict["vector_store"]["environment"] = os.environ["PINECONE_ENVIRONMENT"]
            
            # Meilisearch
            elif store_type == "MEILISEARCH":
                if "MEILISEARCH_URL" in os.environ:
                    config_dict["vector_store"]["url"] = os.environ["MEILISEARCH_URL"]
                if "MEILISEARCH_API_KEY" in os.environ:
                    config_dict["vector_store"]["api_key"] = os.environ["MEILISEARCH_API_KEY"]
            
            # Weaviate
            elif store_type == "WEAVIATE":
                if "WEAVIATE_URL" in os.environ:
                    config_dict["vector_store"]["url"] = os.environ["WEAVIATE_URL"]
                if "WEAVIATE_API_KEY" in os.environ:
                    config_dict["vector_store"]["api_key"] = os.environ["WEAVIATE_API_KEY"]
            
            # Qdrant
            elif store_type == "QDRANT":
                if "QDRANT_URL" in os.environ:
                    config_dict["vector_store"]["url"] = os.environ["QDRANT_URL"]
                if "QDRANT_API_KEY" in os.environ:
                    config_dict["vector_store"]["api_key"] = os.environ["QDRANT_API_KEY"]
        
        # Logging
        if "logging" in config_dict:
            if "LOG_LEVEL" in os.environ:
                config_dict["logging"]["level"] = os.environ["LOG_LEVEL"]
            if "LOG_FILE" in os.environ:
                config_dict["logging"]["output"] = os.environ["LOG_FILE"]
        
        return config_dict
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split(".")
        value = self.config.model_dump()
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def update(self, key: str, value: Any) -> None:
        """
        Update configuration value.
        
        Args:
            key: Configuration key (supports dot notation)
            value: New value
        """
        keys = key.split(".")
        config_dict = self.config.model_dump()
        
        current = config_dict
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]
        
        current[keys[-1]] = value
        self.config = Config(**config_dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """
        Convert configuration to dictionary.
        
        Returns:
            Configuration dictionary
        """
        return self.config.model_dump()
