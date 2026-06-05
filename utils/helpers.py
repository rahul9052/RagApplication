"""
Utility helper functions.
"""

import hashlib
import uuid
from typing import List, Dict, Any, Optional
from pathlib import Path
import re


def generate_id() -> str:
    """Generate a unique ID."""
    return str(uuid.uuid4())


def generate_document_id(file_path: str) -> str:
    """Generate a consistent document ID from file path."""
    return hashlib.md5(file_path.encode()).hexdigest()


def generate_chunk_id(document_id: str, chunk_index: int) -> str:
    """Generate a unique chunk ID."""
    return f"{document_id}_{chunk_index}"


def clean_text(text: str) -> str:
    """Clean and normalize text."""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    # Remove special characters but keep basic punctuation
    text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
    # Strip leading/trailing whitespace
    text = text.strip()
    return text


def truncate_text(text: str, max_length: int = 500) -> str:
    """Truncate text to maximum length."""
    if len(text) <= max_length:
        return text
    return text[:max_length-3] + "..."


def safe_get(dictionary: Dict[str, Any], key: str, default: Any = None) -> Any:
    """Safely get a value from a dictionary."""
    return dictionary.get(key, default)


def ensure_directory(path: str) -> Path:
    """Ensure a directory exists."""
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_file_extension(file_path: str) -> str:
    """Get file extension without the dot."""
    return Path(file_path).suffix.lower().lstrip('.')


def is_supported_file(file_path: str) -> bool:
    """Check if file type is supported."""
    supported_extensions = {
        'pdf', 'docx', 'txt', 'csv', 'xlsx', 'pptx', 'html', 'md'
    }
    ext = get_file_extension(file_path)
    return ext in supported_extensions


def format_metadata(metadata: Dict[str, Any]) -> Dict[str, str]:
    """Format metadata for storage (convert all values to strings)."""
    return {k: str(v) for k, v in metadata.items()}


def merge_metadata(base: Dict[str, Any], additional: Dict[str, Any]) -> Dict[str, Any]:
    """Merge two metadata dictionaries."""
    return {**base, **additional}


def chunk_list(items: List[Any], chunk_size: int) -> List[List[Any]]:
    """Split a list into chunks."""
    return [items[i:i + chunk_size] for i in range(0, len(items), chunk_size)]


def flatten_list(nested_list: List[List[Any]]) -> List[Any]:
    """Flatten a nested list."""
    return [item for sublist in nested_list for item in sublist]
