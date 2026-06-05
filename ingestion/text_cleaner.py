"""
Text cleaning and preprocessing utilities.
"""

import re
from typing import List, Dict, Any

from utils.logger import get_logger

logger = get_logger(__name__)


class TextCleaner:
    """Clean and preprocess text documents."""
    
    def __init__(self, config: Dict[str, Any] = None):
        self.config = config or {}
        self.remove_extra_whitespace = self.config.get("remove_extra_whitespace", True)
        self.remove_special_chars = self.config.get("remove_special_chars", False)
        self.normalize_quotes = self.config.get("normalize_quotes", True)
        self.remove_urls = self.config.get("remove_urls", True)
        self.remove_emails = self.config.get("remove_emails", False)
    
    def clean(self, text: str) -> str:
        """
        Clean text by applying various preprocessing steps.
        
        Args:
            text: Raw text to clean
            
        Returns:
            Cleaned text
        """
        if not text:
            return ""
        
        # Remove URLs
        if self.remove_urls:
            text = self._remove_urls(text)
        
        # Remove emails
        if self.remove_emails:
            text = self._remove_emails(text)
        
        # Normalize quotes
        if self.normalize_quotes:
            text = self._normalize_quotes(text)
        
        # Remove extra whitespace
        if self.remove_extra_whitespace:
            text = self._remove_extra_whitespace(text)
        
        # Remove special characters (optional)
        if self.remove_special_chars:
            text = self._remove_special_chars(text)
        
        return text.strip()
    
    def _remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )
        return url_pattern.sub('', text)
    
    def _remove_emails(self, text: str) -> str:
        """Remove email addresses from text."""
        email_pattern = re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b')
        return email_pattern.sub('', text)
    
    def _normalize_quotes(self, text: str) -> str:
        """Normalize different quote characters."""
        # Replace smart quotes with regular quotes
        text = text.replace('"', '"').replace('"', '"')
        text = text.replace(''', "'").replace(''', "'")
        text = text.replace(''', "'").replace(''', "'")
        return text
    
    def _remove_extra_whitespace(self, text: str) -> str:
        """Remove extra whitespace and normalize line breaks."""
        # Replace multiple spaces with single space
        text = re.sub(r' +', ' ', text)
        # Replace multiple newlines with double newline
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Remove leading/trailing whitespace from lines
        lines = [line.strip() for line in text.split('\n')]
        text = '\n'.join(lines)
        return text
    
    def _remove_special_chars(self, text: str) -> str:
        """Remove special characters but keep basic punctuation."""
        # Keep letters, numbers, spaces, and basic punctuation
        text = re.sub(r'[^\w\s\.\,\!\?\;\:\-\(\)]', '', text)
        return text
    
    def extract_metadata(self, text: str, file_name: str) -> Dict[str, Any]:
        """
        Extract metadata from text.
        
        Args:
            text: The text content
            file_name: The file name
            
        Returns:
            Dictionary of metadata
        """
        metadata = {
            "file_name": file_name,
            "character_count": len(text),
            "word_count": len(text.split()),
            "line_count": len(text.split('\n')),
        }
        
        return metadata
