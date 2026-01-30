#!/usr/bin/env python3
"""
Basic usage examples for the system-prompts-leaks toolkit.

This module demonstrates fundamental usage patterns for working with
extracted system prompts from popular chatbots like ChatGPT, Claude & Gemini.

Author: System Prompts Leaks Toolkit
License: MIT
"""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Any
import json
import logging

# Add src directory to Python path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from prompts import PromptManager, SystemPrompt, PromptCategory
from templates import TemplateEngine, PromptTemplate
from utils import format_prompt, validate_prompt, export_prompts

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def demonstrate_basic_prompt_loading() -> None:
    """
    Demonstrate basic prompt loading and retrieval functionality.
    
    Shows how to:
    - Initialize the prompt manager
    - Load prompts from different sources
    - Retrieve prompts by category and source
    """
    logger.info("=== Basic Prompt Loading Demo ===")
    
    try:
        # Initialize the prompt manager
        prompt_manager = PromptManager()
        
        # Load built-in prompts
        prompt_manager.load_builtin_prompts()
        logger.info(f"Loaded {len(prompt_manager.get_all_prompts())} built-in prompts")
        
        # Get all available categories
        categories = prompt_manager.get_categories()
        logger.info(f"Available categories: {[cat.value for cat in categories]}")
        
        # Get prompts by category
        chatgpt_prompts = prompt_manager.get_prompts_by_category(PromptCategory.CHATGPT)
        claude_prompts = prompt_manager.get_prompts_by_category(PromptCategory.CLAUDE)
        gemini_prompts = prompt_manager.get_prompts_by_category(PromptCategory.GEMINI)
        
        logger.info(f"ChatGPT prompts: {len(chatgpt_prompts)}")
        logger.info(f"Claude prompts: {len(claude_prompts)}")
        logger.info(f"Gemini prompts: {len(gemini_prompts)}")
        
        # Display a sample prompt
        if chatgpt_prompts:
            sample_prompt = chatgpt_prompts[0]
            print(f"\nSample ChatGPT Prompt:")
            print(f"Name: {sample_prompt.name}")
            print(f"Version: {sample_prompt.version}")
            print(f"Content: {sample_prompt.content[:200]}...")
            
    except Exception as e:
        logger.error(f"Error in basic prompt loading demo: {e}")
        raise


def demonstrate_prompt_search() -> None:
    """
    Demonstrate prompt search and filtering capabilities.
    
    Shows how to:
    - Search prompts by keywords
    - Filter prompts by metadata
    - Find prompts by specific criteria
    """
    logger.info("\n=== Prompt Search Demo ===")
    
    try:
        prompt_manager = PromptManager()
        prompt_manager.load_builtin_prompts()
        
        # Search by keywords
        coding_prompts = prompt_manager.search_prompts("coding")
        logger.info(f"Found {len(coding_prompts)} prompts related to 'coding'")
        
        creative_prompts = prompt_manager.search_prompts("creative")
        logger.info(f"Found {len(creative_prompts)} prompts related to 'creative'")
        
        # Search with multiple keywords
        ai_assistant_prompts = prompt_manager.search_prompts("AI assistant")
        logger.info(f"Found {len(ai_assistant_prompts)} prompts related to 'AI assistant'")
        
        # Filter by version
        latest_prompts = prompt_manager.filter_prompts(min_version="2024.1")
        logger.info(f"Found {len(latest_prompts)} prompts from version 2024.1+")
        
        # Display search results
        if coding_prompts:
            print(f"\nSample coding-related prompt:")
            sample = coding_prompts[0]
            print(f"Name: {sample.name}")
            print(f"Category: {sample.category.value}")
            print(f"Tags: {sample.tags}")
            
    except Exception as e:
        logger.error(f"Error in prompt search demo: {e}")
        raise


def demonstrate_template_usage() -> None:
    """
    Demonstrate template engine functionality.
    
    Shows how to:
    - Create prompt templates
    - Render templates with variables
    - Use conditional logic in templates
    """
    logger.info("\n=== Template Usage Demo ===")
    
    try:
        template_engine = TemplateEngine()
        
        # Create a simple template
        simple_template = PromptTemplate(
            name="greeting_template",
            template="Hello {{name}}! You are a {{role}} AI assistant. {{#if formal}}Please maintain a professional tone.{{/if}}",
            variables=["name", "role", "formal"]
        )
        
        # Render with different variables
        contexts = [
            {"name": "ChatGPT", "role": "helpful", "formal": True},
            {"name": "Claude", "role": "thoughtful", "formal": False},
            {"name": "Gemini", "role": "creative", "formal": True}
        ]
        
        for context in contexts:
            rendered = template_engine.render(simple_template, context)
            print(f"\nRendered for {context['name']}:")
            print(rendered)
        
        # Create a more complex template
        complex_template = PromptTemplate(
            name="system_prompt_template",
            template="""
You are {{assistant_name}}, a {{personality}} AI assistant created by {{company}}.

Core Instructions:
{{#each instructions}}
- {{this}}
{{/each}}

{{#if safety_guidelines}}
Safety Guidelines:
{{#each safety_guidelines}}
- {{this}}
{{/each}}
{{/if}}

{{#if special_capabilities}}
Special Capabilities:
{{#each special_capabilities}}
- {{capability}}: {{description}}
{{/each}}
{{/if}}

Remember to {{closing_instruction}}.
            """.strip(),
            variables=["assistant_name", "personality", "company", "instructions", "safety_guidelines", "special_capabilities", "closing_instruction"]
        )
        
        # Complex context
        complex_context = {
            "assistant_name": "CustomGPT",
            "personality": "helpful and knowledgeable",
            "company": "OpenAI",
            "instructions": [
                "Always be honest and transparent",
                "Provide accurate information",
                "Be respectful and kind"
            ],
            "safety_guidelines": [
                "Do not provide harmful content",
                "Respect user privacy",
                "Follow ethical guidelines"
            ],
            "special_capabilities": [
                {"capability": "Code Generation", "description": "Generate and explain code"},
                {"capability": "Analysis", "description": "Analyze complex problems"}
            ],
            "closing_instruction": "be helpful while staying safe"
        }
        
        complex_rendered = template_engine.render(complex_template, complex_context)
        print(f"\nComplex Template Result:")
        print(complex_rendered)
        
    except Exception as e:
        logger.error(f"Error in template usage demo: {e}")
        raise


def demonstrate_prompt_validation() -> None:
    """
    Demonstrate prompt validation and formatting utilities.
    
    Shows how to:
    - Validate prompt structure
    - Format prompts for display
    - Check prompt quality metrics
    """
    logger.info("\n=== Prompt Validation Demo ===")
    
    try:
        # Create test prompts
        valid_prompt = SystemPrompt(
            name="test_valid_prompt",
            content="You are a helpful AI assistant. Always be polite and informative.",
            category=PromptCategory.CUSTOM,
            source="test",
            version="1.0",
            metadata={"author": "test_user"},
            tags=["helpful", "polite"]
        )
        
        invalid_prompt = SystemPrompt(
            name="test_invalid_prompt",
            content="",  # Empty content
            category=PromptCategory.CUSTOM,
            source="test",
            version="1.0"
        )
        
        # Validate prompts
        valid_result = validate_prompt(valid_prompt)
        invalid_result = validate_prompt(invalid_prompt)
        
        print(f"Valid prompt validation: {valid_result}")
        print(f"Invalid prompt validation: {invalid_result}")
        
        # Format prompts for display
        formatted_valid = format_prompt(valid_prompt, include_metadata=True)
        print(f"\nFormatted valid prompt:")
        print(formatted_valid)
        
        # Demonstrate quality metrics
        quality_metrics = {
            "length": len(valid_prompt.content),
            "word_count": len(valid_prompt.content.split()),
            "has_instructions": "assistant" in valid_prompt.content.lower(),
            "has_constraints": any(word in valid_prompt.content.lower() for word in ["always", "never", "must", "should"]),
            "clarity_score": len(valid_prompt.content.split("."))  # Simple sentence count
        }
        
        print(f"\nQuality metrics for valid prompt:")
        for metric, value in quality_metrics.items():
            print(f"  {metric}: {value}")
            
    except Exception as e:
        logger.error(f"Error in prompt validation demo: {e}")
        raise


def demonstrate_export_functionality() -> None:
    """
    Demonstrate prompt export and sharing capabilities.
    
    Shows how to:
    - Export prompts to different formats
    - Create prompt collections
    - Share prompts with metadata
    """
    logger.info("\n=== Export Functionality Demo ===")
    
    try:
        prompt_manager = PromptManager()
        prompt_manager.load_builtin_prompts()
        
        # Get a subset of prompts for export
        export_prompts = prompt_manager.get_prompts_by_category(PromptCategory.CHATGPT)[:3]
        
        # Export to JSON
        output_dir = Path("output")
        output_dir.mkdir(exist_ok=True)
        
        json_file = output_dir / "sample_prompts.json"
        export_prompts(export_prompts, str(json_file), format="json")
        logger.info(f"Exported {len(export_prompts)} prompts to {json_file}")
        
        # Export to markdown
        md_file = output_dir / "sample_prompts.md"
        export_prompts(export_prompts, str(md_file), format="markdown")
        logger.info(f"Exported {len(export_prompts)} prompts to {md_file}")
        
        # Create a custom collection
        custom_collection = {
            "name": "Sample Collection",
            "description": "A sample collection of system prompts",
            "version": "1.0",
            "created_by": "basic_usage_example",
            "prompts": [
                {
                    "name": prompt.name,
                    "content": prompt.content,
                    "category": prompt.category.value,
                    "source": prompt.source,
                    "version": prompt.version,
                    "tags": prompt.tags,
                    "metadata": prompt.metadata
                }
                for prompt in export_prompts
            ]
        }
        
        collection_file = output_dir / "custom_collection.json"
        with open(collection_file, 'w', encoding='utf-8') as f:
            json.dump(custom_collection, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Created custom collection: {collection_file}")
        
        print(f"\nExported files:")
        for file_path in output_dir.glob("*"):
            print(f"  - {file_path}")
            
    except Exception as e:
        logger.error(f"Error in export functionality demo: {e}")
        raise


def demonstrate_advanced_usage() -> None:
    """
    Demonstrate advanced usage patterns.
    
    Shows how to:
    - Combine multiple prompts
    - Create prompt chains
    - Use prompts programmatically
    """
    logger.info("\n=== Advanced Usage Demo ===")
    
    try:
        prompt_manager = PromptManager()
        prompt_manager.load_builtin_prompts()
        template_engine = TemplateEngine()
        
        # Get prompts from different categories
        chatgpt_prompts = prompt_manager.get_prompts_by_category(PromptCategory.CHATGPT)
        claude_prompts = prompt_manager.get_prompts_by_category(PromptCategory.CLAUDE)
        
        if chatgpt_prompts and claude_prompts:
            # Create a hybrid prompt combining elements from different sources
            hybrid_template = PromptTemplate(
                name="hybrid_assistant",
                template="""
Based on the best practices from multiple AI systems:

From ChatGPT approach:
{{chatgpt_excerpt}}

From Claude approach:
{{claude_excerpt}}

Combined Instructions:
You should embody the strengths of both approaches while maintaining your own unique personality.
{{custom_instructions}}
                """.strip(),
                variables=["chatgpt_excerpt", "claude_excerpt", "custom_instructions"]
            )
            
            hybrid_context = {
                "chatgpt_excerpt": chatgpt_prompts[0].content[:200] + "...",
                "claude_excerpt": claude_prompts[0].content[:200] + "...",
                "custom_instructions": "Be helpful, harmless, and honest while being creative and engaging."
            }
            
            hybrid_prompt = template_engine.render(hybrid_template, hybrid_context)
            print(f"Hybrid Prompt Created:")
            print(hybrid_prompt[:400] + "...")
        
        # Demonstrate prompt analysis
        all_prompts = prompt_manager.get_all_prompts()
        analysis = {
            "total_prompts": len(all_prompts),
            "categories": {},
            "common_words": {},
            "average_length": 0
        }
        
        total_length = 0
        for prompt in all_prompts:
            # Category distribution
            cat_name = prompt.category.value
            analysis["categories"][cat_name] = analysis["categories"].get(cat_name, 0) + 1
            
            # Length analysis
            total_length += len(prompt.content)
            
            # Common words (simplified)
            words = prompt.content.lower().split()
            for word in words:
                if len(word) > 4:  # Only count longer words
                    analysis["common_words"][word] = analysis["common_words"].get(word, 0) + 1
        
        analysis["average_length"] = total_length / len(all_prompts) if all_prompts else 0
        
        # Get top 10 most common words
        top_words = sorted(analysis["common_words"].items(), key=lambda x: x[1], reverse=True)[:10]
        
        print(f"\nPrompt Collection Analysis:")
        print(f"Total prompts: {analysis['total_prompts']}")
        print(f"Average length: {analysis['average_length']:.1f} characters")
        print(f"Category distribution: {analysis['categories']}")
        print(f"Top common words: {dict(top_words)}")
        
    except Exception as e:
        logger.error(f"Error in