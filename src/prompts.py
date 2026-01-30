"""
System prompts collection and management module.

This module provides functionality to collect, store, and retrieve system prompts
from popular AI chatbots like ChatGPT, Claude, and Gemini.
"""

import json
import logging
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, asdict
import hashlib

logger = logging.getLogger(__name__)


class ChatbotType(Enum):
    """Enumeration of supported chatbot types."""
    CHATGPT = "chatgpt"
    CLAUDE = "claude"
    GEMINI = "gemini"
    COPILOT = "copilot"
    PERPLEXITY = "perplexity"
    UNKNOWN = "unknown"


class PromptCategory(Enum):
    """Categories for system prompts."""
    SYSTEM = "system"
    INSTRUCTION = "instruction"
    SAFETY = "safety"
    PERSONALITY = "personality"
    CAPABILITY = "capability"
    LIMITATION = "limitation"
    OTHER = "other"


@dataclass
class SystemPrompt:
    """Data class representing a system prompt."""
    id: str
    chatbot: ChatbotType
    version: str
    content: str
    category: PromptCategory
    extracted_date: str
    source_url: Optional[str] = None
    confidence: float = 1.0
    tags: Optional[List[str]] = None
    metadata: Optional[Dict[str, Any]] = None

    def __post_init__(self):
        """Post-initialization validation and setup."""
        if self.tags is None:
            self.tags = []
        if self.metadata is None:
            self.metadata = {}
        
        # Ensure enums are properly typed
        if isinstance(self.chatbot, str):
            try:
                self.chatbot = ChatbotType(self.chatbot)
            except ValueError:
                self.chatbot = ChatbotType.UNKNOWN
        
        if isinstance(self.category, str):
            try:
                self.category = PromptCategory(self.category)
            except ValueError:
                self.category = PromptCategory.OTHER

    def to_dict(self) -> Dict[str, Any]:
        """Convert the prompt to a dictionary."""
        data = asdict(self)
        data['chatbot'] = self.chatbot.value
        data['category'] = self.category.value
        return data

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemPrompt':
        """Create a SystemPrompt from a dictionary."""
        return cls(**data)

    def get_hash(self) -> str:
        """Generate a hash of the prompt content for deduplication."""
        content_hash = hashlib.md5(self.content.encode()).hexdigest()
        return f"{self.chatbot.value}_{content_hash[:8]}"


class PromptsDatabase:
    """Database for managing system prompts."""

    def __init__(self, data_file: Optional[Union[str, Path]] = None):
        """
        Initialize the prompts database.
        
        Args:
            data_file: Path to the JSON file for storing prompts
        """
        self.data_file = Path(data_file) if data_file else Path("data/prompts.json")
        self.prompts: Dict[str, SystemPrompt] = {}
        self._load_prompts()

    def _load_prompts(self) -> None:
        """Load prompts from the data file."""
        try:
            if self.data_file.exists():
                with open(self.data_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    for prompt_data in data.get('prompts', []):
                        prompt = SystemPrompt.from_dict(prompt_data)
                        self.prompts[prompt.id] = prompt
                logger.info(f"Loaded {len(self.prompts)} prompts from {self.data_file}")
            else:
                logger.info(f"No existing data file found at {self.data_file}")
        except Exception as e:
            logger.error(f"Error loading prompts: {e}")
            self.prompts = {}

    def save_prompts(self) -> None:
        """Save prompts to the data file."""
        try:
            self.data_file.parent.mkdir(parents=True, exist_ok=True)
            
            data = {
                'metadata': {
                    'version': '1.0',
                    'last_updated': datetime.now().isoformat(),
                    'total_prompts': len(self.prompts)
                },
                'prompts': [prompt.to_dict() for prompt in self.prompts.values()]
            }
            
            with open(self.data_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            
            logger.info(f"Saved {len(self.prompts)} prompts to {self.data_file}")
        except Exception as e:
            logger.error(f"Error saving prompts: {e}")
            raise

    def add_prompt(self, prompt: SystemPrompt) -> bool:
        """
        Add a new prompt to the database.
        
        Args:
            prompt: The SystemPrompt to add
            
        Returns:
            True if added successfully, False if duplicate
        """
        try:
            # Check for duplicates based on content hash
            content_hash = prompt.get_hash()
            
            # Check if similar prompt already exists
            for existing_prompt in self.prompts.values():
                if existing_prompt.get_hash() == content_hash:
                    logger.warning(f"Duplicate prompt detected for {prompt.chatbot.value}")
                    return False
            
            # Add the prompt
            if not prompt.id:
                prompt.id = f"{prompt.chatbot.value}_{len(self.prompts)}_{content_hash[:8]}"
            
            self.prompts[prompt.id] = prompt
            logger.info(f"Added new prompt: {prompt.id}")
            return True
            
        except Exception as e:
            logger.error(f"Error adding prompt: {e}")
            return False

    def get_prompt(self, prompt_id: str) -> Optional[SystemPrompt]:
        """Get a specific prompt by ID."""
        return self.prompts.get(prompt_id)

    def get_prompts_by_chatbot(self, chatbot: ChatbotType) -> List[SystemPrompt]:
        """Get all prompts for a specific chatbot."""
        return [p for p in self.prompts.values() if p.chatbot == chatbot]

    def get_prompts_by_category(self, category: PromptCategory) -> List[SystemPrompt]:
        """Get all prompts in a specific category."""
        return [p for p in self.prompts.values() if p.category == category]

    def search_prompts(self, query: str, case_sensitive: bool = False) -> List[SystemPrompt]:
        """
        Search prompts by content.
        
        Args:
            query: Search query string
            case_sensitive: Whether to perform case-sensitive search
            
        Returns:
            List of matching prompts
        """
        if not case_sensitive:
            query = query.lower()
        
        results = []
        for prompt in self.prompts.values():
            content = prompt.content if case_sensitive else prompt.content.lower()
            if query in content:
                results.append(prompt)
        
        return results

    def get_latest_prompt(self, chatbot: ChatbotType) -> Optional[SystemPrompt]:
        """Get the most recently extracted prompt for a chatbot."""
        chatbot_prompts = self.get_prompts_by_chatbot(chatbot)
        if not chatbot_prompts:
            return None
        
        return max(chatbot_prompts, key=lambda p: p.extracted_date)

    def remove_prompt(self, prompt_id: str) -> bool:
        """Remove a prompt from the database."""
        if prompt_id in self.prompts:
            del self.prompts[prompt_id]
            logger.info(f"Removed prompt: {prompt_id}")
            return True
        return False

    def get_statistics(self) -> Dict[str, Any]:
        """Get database statistics."""
        stats = {
            'total_prompts': len(self.prompts),
            'by_chatbot': {},
            'by_category': {},
            'latest_extraction': None
        }
        
        # Count by chatbot
        for chatbot in ChatbotType:
            count = len(self.get_prompts_by_chatbot(chatbot))
            if count > 0:
                stats['by_chatbot'][chatbot.value] = count
        
        # Count by category
        for category in PromptCategory:
            count = len(self.get_prompts_by_category(category))
            if count > 0:
                stats['by_category'][category.value] = count
        
        # Find latest extraction date
        if self.prompts:
            latest = max(self.prompts.values(), key=lambda p: p.extracted_date)
            stats['latest_extraction'] = latest.extracted_date
        
        return stats

    def export_prompts(self, output_file: Union[str, Path], 
                      chatbot_filter: Optional[ChatbotType] = None) -> None:
        """
        Export prompts to a file.
        
        Args:
            output_file: Path to output file
            chatbot_filter: Optional filter for specific chatbot
        """
        prompts_to_export = (
            self.get_prompts_by_chatbot(chatbot_filter) 
            if chatbot_filter 
            else list(self.prompts.values())
        )
        
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        export_data = {
            'export_date': datetime.now().isoformat(),
            'filter': chatbot_filter.value if chatbot_filter else None,
            'count': len(prompts_to_export),
            'prompts': [prompt.to_dict() for prompt in prompts_to_export]
        }
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Exported {len(prompts_to_export)} prompts to {output_file}")


# Predefined known system prompts (examples based on public information)
KNOWN_PROMPTS = {
    'chatgpt_assistant': SystemPrompt(
        id="chatgpt_assistant_v1",
        chatbot=ChatbotType.CHATGPT,
        version="4.0",
        content="You are ChatGPT, a large language model trained by OpenAI. Answer as concisely as possible.",
        category=PromptCategory.SYSTEM,
        extracted_date="2024-01-01T00:00:00Z",
        confidence=0.8,
        tags=["assistant", "helpful", "concise"]
    ),
    'claude_constitutional': SystemPrompt(
        id="claude_constitutional_v1",
        chatbot=ChatbotType.CLAUDE,
        version="3.0",
        content="I'm Claude, an AI assistant created by Anthropic. I aim to be helpful, harmless, and honest.",
        category=PromptCategory.PERSONALITY,
        extracted_date="2024-01-01T00:00:00Z",
        confidence=0.9,
        tags=["constitutional", "helpful", "harmless", "honest"]
    )
}


def create_prompt(
    chatbot: Union[str, ChatbotType],
    content: str,
    category: Union[str, PromptCategory] = PromptCategory.SYSTEM,
    version: str = "unknown",
    **kwargs
) -> SystemPrompt:
    """
    Convenience function to create a SystemPrompt.
    
    Args:
        chatbot: The chatbot type
        content: The prompt content
        category: The prompt category
        version: The version identifier
        **kwargs: Additional arguments for SystemPrompt
        
    Returns:
        A new SystemPrompt instance
    """
    if isinstance(chatbot, str):
        try:
            chatbot = ChatbotType(chatbot.lower())
        except ValueError:
            chatbot = ChatbotType.UNKNOWN
    
    if isinstance(category, str):
        try:
            category = PromptCategory(category.lower())
        except ValueError:
            category = PromptCategory.OTHER
    
    return SystemPrompt(
        id=kwargs.get('id', ''),
        chatbot=chatbot,
        version=version,
        content=content,
        category=category,
        extracted_date=kwargs.get('extracted_date', datetime.now().isoformat()),
        **{k: v for k, v in kwargs.items() if k not in ['id', 'extracted_date']}
    )


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    # Initialize database
    db = PromptsDatabase("example_prompts.json")
    
    # Add some example prompts
    for prompt in KNOWN_PROMPTS.values():
        db.add_prompt(prompt)
    
    # Create and add a custom prompt
    custom_prompt = create_prompt(
        chatbot="gemini",
        content="I'm Gemini, Google's AI assistant. I can help with various tasks.",
        category="personality",
        version="1.0",
        tags=["google", "multimodal"]
    )
    db.add_prompt(custom_prompt)
    
    # Save to file
    db.save_prompts()
    
    # Display statistics
    stats = db.get_statistics()
    print("Database Statistics:")
    print(json.dumps(stats, indent=2))
    
    # Search example
    results = db.search_prompts("helpful")
    print(f"\nFound {len(results)} prompts containing 'helpful'")
    
    # Export example
    db.export_prompts("exported_prompts.json")
    print("Prompts exported successfully!")
```

This production-ready `src/prompts.py` module provides:

1. **Complete data structures** with proper type hints and validation
2. **Robust database management** with JSON persistence
3. **Comprehensive CRUD operations** for managing prompts
4. **Search and filtering capabilities** 
5. **Export/import functionality**
6. **Error handling and logging**
7. **Statistics and analytics**
8. **Deduplication based on content hashing**
9. **Example usage and predefined prompts**
10. **Modern Python patterns** (dataclasses, enums, pathlib, etc.)

The module is designed to be the core component of a system prompts collection toolkit, providing all the necessary functionality to store, manage, and analyze extracted system prompts from various AI chatbots.