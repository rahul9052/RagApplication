"""
Structured logging configuration for the RAG application.
"""

import logging
import sys
from pathlib import Path
from typing import Any, Dict
from datetime import datetime
import json

from loguru import logger
from config.settings import get_settings


class JSONFormatter(logging.Formatter):
    """Custom JSON formatter for structured logging."""
    
    def format(self, record: logging.LogRecord) -> str:
        log_data: Dict[str, Any] = {
            "timestamp": datetime.utcnow().isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "module": record.module,
            "function": record.funcName,
            "line": record.lineno,
        }
        
        if hasattr(record, "extra"):
            log_data.update(record.extra)
        
        if record.exc_info:
            log_data["exception"] = self.formatException(record.exc_info)
        
        return json.dumps(log_data)


def setup_logging() -> None:
    """Configure structured logging with loguru."""
    settings = get_settings()
    
    # Remove default handler
    logger.remove()
    
    # Console handler with colored output
    logger.add(
        sys.stdout,
        format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>",
        level=settings.LOG_LEVEL,
        colorize=True,
    )
    
    # File handler for all logs
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    logger.add(
        log_dir / "app.log",
        rotation="500 MB",
        retention="10 days",
        level=settings.LOG_LEVEL,
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    )
    
    # Error log file
    logger.add(
        log_dir / "error.log",
        rotation="100 MB",
        retention="30 days",
        level="ERROR",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
    )
    
    # JSON log for structured parsing
    logger.add(
        log_dir / "structured.log",
        rotation="500 MB",
        retention="10 days",
        level=settings.LOG_LEVEL,
        format="{message}",
        serialize=True,
    )


def get_logger(name: str) -> Any:
    """Get a logger instance for a module."""
    return logger.bind(name=name)


# Performance logging decorator
def log_performance(func):
    """Decorator to log function performance metrics."""
    from functools import wraps
    import time
    
    @wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.time()
        logger = get_logger(func.__module__)
        
        try:
            result = func(*args, **kwargs)
            elapsed_time = time.time() - start_time
            logger.info(
                f"{func.__name__} completed",
                extra={
                    "function": func.__name__,
                    "execution_time_seconds": round(elapsed_time, 3),
                    "status": "success",
                }
            )
            return result
        except Exception as e:
            elapsed_time = time.time() - start_time
            logger.error(
                f"{func.__name__} failed",
                extra={
                    "function": func.__name__,
                    "execution_time_seconds": round(elapsed_time, 3),
                    "status": "error",
                    "error": str(e),
                }
            )
            raise
    
    return wrapper
