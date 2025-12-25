"""Logging utilities for RAG-Core."""

import json
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from loguru import logger


class LoggerManager:
    """Manages logging configuration and formatting."""
    
    _instance: Optional["LoggerManager"] = None
    _initialized: bool = False
    
    def __new__(cls) -> "LoggerManager":
        """Singleton pattern."""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        """Initialize logger manager."""
        if not self._initialized:
            self._initialized = True
            self._configure_default()
    
    def _configure_default(self) -> None:
        """Configure default logging."""
        logger.remove()  # Remove default handler
        logger.add(
            sys.stderr,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
            level="INFO"
        )
    
    def configure(self, config: Dict[str, Any]) -> None:
        """
        Configure logging from configuration.
        
        Args:
            config: Logging configuration dictionary
        """
        logger.remove()  # Remove all handlers
        
        level = config.get("level", "INFO")
        log_format = config.get("format", "text")
        output_file = config.get("output", "logs/rag_core.log")
        rotation = config.get("rotation", "10 MB")
        retention = config.get("retention", "30 days")
        console_output = config.get("console_output", True)
        
        # Console handler
        if console_output:
            if log_format == "json":
                logger.add(
                    sys.stderr,
                    format="{message}",
                    level=level,
                    serialize=True
                )
            else:
                logger.add(
                    sys.stderr,
                    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
                    level=level
                )
        
        # File handler
        if output_file:
            output_path = Path(output_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            
            if log_format == "json":
                logger.add(
                    output_file,
                    format="{message}",
                    level=level,
                    rotation=rotation,
                    retention=retention,
                    serialize=True
                )
            else:
                logger.add(
                    output_file,
                    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
                    level=level,
                    rotation=rotation,
                    retention=retention
                )
    
    @staticmethod
    def get_logger(name: str = __name__):
        """
        Get a logger instance.
        
        Args:
            name: Logger name
            
        Returns:
            Logger instance
        """
        return logger.bind(name=name)


def log_event(event_type: str, data: Dict[str, Any], level: str = "INFO") -> None:
    """
    Log a structured event.
    
    Args:
        event_type: Type of event
        data: Event data
        level: Log level
    """
    event = {
        "event_type": event_type,
        **data
    }
    
    log_func = getattr(logger, level.lower(), logger.info)
    log_func(json.dumps(event))


# Initialize logger manager
logger_manager = LoggerManager()

# Export configured logger
rag_logger = logger_manager.get_logger("rag_core")
