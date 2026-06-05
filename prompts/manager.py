"""
Prompt management system.
"""

from pathlib import Path
from typing import Dict, Any, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class PromptManager:
    """Manage and load prompts from files."""
    
    def __init__(self, prompts_dir: str = "prompts"):
        self.prompts_dir = Path(prompts_dir)
        self._prompts: Dict[str, str] = {}
        self._load_prompts()
    
    def _load_prompts(self) -> None:
        """Load all prompts from the prompts directory."""
        if not self.prompts_dir.exists():
            logger.warning(f"Prompts directory does not exist: {self.prompts_dir}")
            return
        
        for prompt_file in self.prompts_dir.glob("*.txt"):
            prompt_name = prompt_file.stem
            try:
                with open(prompt_file, 'r', encoding='utf-8') as f:
                    self._prompts[prompt_name] = f.read()
                logger.info(f"Loaded prompt: {prompt_name}")
            except Exception as e:
                logger.error(f"Error loading prompt {prompt_file}: {e}")
    
    def get_prompt(self, name: str, **kwargs) -> str:
        """
        Get a prompt by name with variable substitution.
        
        Args:
            name: The prompt name
            **kwargs: Variables to substitute in the prompt
            
        Returns:
            The prompt with variables substituted
        """
        if name not in self._prompts:
            logger.warning(f"Prompt not found: {name}")
            return ""
        
        prompt = self._prompts[name]
        
        # Substitute variables
        for key, value in kwargs.items():
            prompt = prompt.replace(f"{{{key}}}", str(value))
        
        return prompt
    
    def list_prompts(self) -> list:
        """List all available prompt names."""
        return list(self._prompts.keys())
    
    def add_prompt(self, name: str, content: str) -> None:
        """
        Add a prompt dynamically.
        
        Args:
            name: The prompt name
            content: The prompt content
        """
        self._prompts[name] = content
        logger.info(f"Added prompt dynamically: {name}")
