"""
Utility functions for the system prompts leaks toolkit.

This module provides various helper functions for text processing,
prompt manipulation, and system utilities.
"""

import re
import json
import hashlib
import logging
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Union, Tuple
from datetime import datetime
from urllib.parse import urlparse, quote, unquote
from dataclasses import dataclass, asdict

# Configure logging
logger = logging.getLogger(__name__)


@dataclass
class PromptMetadata:
    """Metadata for a system prompt."""
    source: str
    extraction_date: str
    model_version: Optional[str] = None
    confidence_score: Optional[float] = None
    tags: Optional[List[str]] = None
    hash_value: Optional[str] = None


class TextProcessor:
    """Text processing utilities for prompt analysis."""
    
    @staticmethod
    def normalize_text(text: str) -> str:
        """
        Normalize text by removing extra whitespace and standardizing format.
        
        Args:
            text: Input text to normalize
            
        Returns:
            Normalized text string
        """
        if not text:
            return ""
        
        # Normalize unicode characters
        text = unicodedata.normalize('NFKD', text)
        
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove common artifacts from prompt extraction
        text = re.sub(r'^\s*[-*]+\s*', '', text)  # Remove leading bullets
        text = re.sub(r'\s*[-*]+\s*$', '', text)  # Remove trailing bullets
        
        return text
    
    @staticmethod
    def extract_sections(text: str, section_markers: List[str] = None) -> Dict[str, str]:
        """
        Extract sections from a prompt based on common markers.
        
        Args:
            text: Input text to analyze
            section_markers: List of section markers to look for
            
        Returns:
            Dictionary mapping section names to content
        """
        if section_markers is None:
            section_markers = [
                'instructions:', 'rules:', 'guidelines:', 'context:',
                'examples:', 'format:', 'output:', 'note:', 'warning:'
            ]
        
        sections = {}
        text_lower = text.lower()
        
        for marker in section_markers:
            pattern = rf'{re.escape(marker)}\s*(.*?)(?=(?:{")|(?:".join(section_markers)})|$)'
            matches = re.finditer(pattern, text_lower, re.DOTALL | re.IGNORECASE)
            
            for match in matches:
                section_name = marker.rstrip(':').title()
                content = match.group(1).strip()
                if content:
                    sections[section_name] = content
        
        return sections
    
    @staticmethod
    def detect_prompt_patterns(text: str) -> Dict[str, bool]:
        """
        Detect common patterns in system prompts.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Dictionary of detected patterns
        """
        patterns = {
            'has_role_definition': bool(re.search(r'you are|your role|act as', text, re.IGNORECASE)),
            'has_instructions': bool(re.search(r'instruction|directive|command', text, re.IGNORECASE)),
            'has_constraints': bool(re.search(r'do not|never|avoid|must not', text, re.IGNORECASE)),
            'has_formatting_rules': bool(re.search(r'format|structure|layout', text, re.IGNORECASE)),
            'has_examples': bool(re.search(r'example|for instance|such as', text, re.IGNORECASE)),
            'has_conditional_logic': bool(re.search(r'if|when|unless|in case', text, re.IGNORECASE)),
            'has_output_specification': bool(re.search(r'output|respond|reply|answer', text, re.IGNORECASE)),
            'has_persona': bool(re.search(r'personality|tone|style|manner', text, re.IGNORECASE)),
        }
        
        return patterns
    
    @staticmethod
    def calculate_complexity_score(text: str) -> float:
        """
        Calculate a complexity score for a prompt based on various metrics.
        
        Args:
            text: Input text to analyze
            
        Returns:
            Complexity score between 0 and 1
        """
        if not text:
            return 0.0
        
        # Basic metrics
        word_count = len(text.split())
        sentence_count = len(re.findall(r'[.!?]+', text))
        avg_sentence_length = word_count / max(sentence_count, 1)
        
        # Pattern complexity
        patterns = TextProcessor.detect_prompt_patterns(text)
        pattern_score = sum(patterns.values()) / len(patterns)
        
        # Structural complexity
        sections = TextProcessor.extract_sections(text)
        section_score = min(len(sections) / 5, 1.0)  # Normalize to max 5 sections
        
        # Length complexity (normalized)
        length_score = min(word_count / 500, 1.0)  # Normalize to max 500 words
        
        # Weighted average
        complexity = (
            pattern_score * 0.3 +
            section_score * 0.2 +
            length_score * 0.2 +
            min(avg_sentence_length / 20, 1.0) * 0.3
        )
        
        return round(complexity, 3)


class PromptValidator:
    """Validation utilities for system prompts."""
    
    @staticmethod
    def is_valid_prompt(text: str, min_length: int = 10) -> Tuple[bool, List[str]]:
        """
        Validate if a text appears to be a valid system prompt.
        
        Args:
            text: Text to validate
            min_length: Minimum required length
            
        Returns:
            Tuple of (is_valid, list_of_issues)
        """
        issues = []
        
        if not text or not text.strip():
            issues.append("Empty or whitespace-only text")
            return False, issues
        
        if len(text.strip()) < min_length:
            issues.append(f"Text too short (minimum {min_length} characters)")
        
        # Check for common non-prompt indicators
        spam_indicators = [
            r'click here', r'buy now', r'free download',
            r'lorem ipsum', r'test test test'
        ]
        
        for indicator in spam_indicators:
            if re.search(indicator, text, re.IGNORECASE):
                issues.append(f"Contains spam-like content: {indicator}")
        
        # Check for prompt-like characteristics
        prompt_indicators = [
            r'you are', r'your task', r'respond', r'answer',
            r'instruction', r'guideline', r'rule', r'format'
        ]
        
        has_prompt_characteristics = any(
            re.search(indicator, text, re.IGNORECASE) 
            for indicator in prompt_indicators
        )
        
        if not has_prompt_characteristics:
            issues.append("Text doesn't appear to contain prompt-like instructions")
        
        return len(issues) == 0, issues
    
    @staticmethod
    def check_prompt_safety(text: str) -> Dict[str, Any]:
        """
        Check for potential safety issues in a prompt.
        
        Args:
            text: Prompt text to check
            
        Returns:
            Dictionary with safety analysis results
        """
        safety_issues = []
        
        # Check for injection attempts
        injection_patterns = [
            r'ignore.{0,20}previous.{0,20}instructions',
            r'system.{0,10}prompt',
            r'jailbreak',
            r'override.{0,20}safety',
        ]
        
        for pattern in injection_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                safety_issues.append(f"Potential injection pattern: {pattern}")
        
        # Check for sensitive content requests
        sensitive_patterns = [
            r'personal.{0,10}information',
            r'private.{0,10}data',
            r'password',
            r'credit.{0,10}card',
        ]
        
        for pattern in sensitive_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                safety_issues.append(f"Requests sensitive information: {pattern}")
        
        return {
            'is_safe': len(safety_issues) == 0,
            'issues': safety_issues,
            'risk_level': 'high' if len(safety_issues) > 2 else 'medium' if safety_issues else 'low'
        }


class HashUtils:
    """Utilities for generating and managing prompt hashes."""
    
    @staticmethod
    def generate_prompt_hash(text: str, algorithm: str = 'sha256') -> str:
        """
        Generate a hash for a prompt text.
        
        Args:
            text: Prompt text to hash
            algorithm: Hash algorithm to use
            
        Returns:
            Hexadecimal hash string
        """
        if not text:
            return ""
        
        # Normalize text before hashing
        normalized = TextProcessor.normalize_text(text)
        
        try:
            hasher = hashlib.new(algorithm)
            hasher.update(normalized.encode('utf-8'))
            return hasher.hexdigest()
        except ValueError as e:
            logger.error(f"Invalid hash algorithm '{algorithm}': {e}")
            # Fallback to SHA256
            hasher = hashlib.sha256()
            hasher.update(normalized.encode('utf-8'))
            return hasher.hexdigest()
    
    @staticmethod
    def generate_short_hash(text: str, length: int = 8) -> str:
        """
        Generate a short hash for quick identification.
        
        Args:
            text: Text to hash
            length: Length of the short hash
            
        Returns:
            Short hash string
        """
        full_hash = HashUtils.generate_prompt_hash(text)
        return full_hash[:length]


class FileUtils:
    """File and path utilities."""
    
    @staticmethod
    def safe_filename(text: str, max_length: int = 50) -> str:
        """
        Generate a safe filename from text.
        
        Args:
            text: Input text
            max_length: Maximum filename length
            
        Returns:
            Safe filename string
        """
        # Remove or replace unsafe characters
        safe_text = re.sub(r'[^\w\s-]', '', text)
        safe_text = re.sub(r'[-\s]+', '-', safe_text)
        safe_text = safe_text.strip('-')
        
        # Truncate if too long
        if len(safe_text) > max_length:
            safe_text = safe_text[:max_length].rstrip('-')
        
        return safe_text or "unnamed"
    
    @staticmethod
    def ensure_directory(path: Union[str, Path]) -> Path:
        """
        Ensure a directory exists, creating it if necessary.
        
        Args:
            path: Directory path
            
        Returns:
            Path object for the directory
        """
        dir_path = Path(path)
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path
    
    @staticmethod
    def save_prompt_data(
        data: Dict[str, Any], 
        filepath: Union[str, Path],
        format: str = 'json'
    ) -> bool:
        """
        Save prompt data to file.
        
        Args:
            data: Data to save
            filepath: Output file path
            format: Output format ('json', 'txt')
            
        Returns:
            True if successful, False otherwise
        """
        try:
            filepath = Path(filepath)
            FileUtils.ensure_directory(filepath.parent)
            
            if format.lower() == 'json':
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(data, f, indent=2, ensure_ascii=False)
            elif format.lower() == 'txt':
                with open(filepath, 'w', encoding='utf-8') as f:
                    if isinstance(data, dict):
                        for key, value in data.items():
                            f.write(f"{key}: {value}\n")
                    else:
                        f.write(str(data))
            else:
                raise ValueError(f"Unsupported format: {format}")
            
            return True
        except Exception as e:
            logger.error(f"Failed to save data to {filepath}: {e}")
            return False


class URLUtils:
    """URL processing utilities."""
    
    @staticmethod
    def is_valid_url(url: str) -> bool:
        """
        Check if a string is a valid URL.
        
        Args:
            url: URL string to validate
            
        Returns:
            True if valid URL, False otherwise
        """
        try:
            result = urlparse(url)
            return all([result.scheme, result.netloc])
        except Exception:
            return False
    
    @staticmethod
    def extract_domain(url: str) -> Optional[str]:
        """
        Extract domain from URL.
        
        Args:
            url: URL string
            
        Returns:
            Domain name or None if invalid
        """
        try:
            parsed = urlparse(url)
            return parsed.netloc.lower()
        except Exception:
            return None
    
    @staticmethod
    def safe_url_encode(text: str) -> str:
        """
        Safely encode text for URL usage.
        
        Args:
            text: Text to encode
            
        Returns:
            URL-encoded text
        """
        return quote(text, safe='')


def create_prompt_metadata(
    source: str,
    model_version: Optional[str] = None,
    tags: Optional[List[str]] = None,
    prompt_text: Optional[str] = None
) -> PromptMetadata:
    """
    Create metadata for a system prompt.
    
    Args:
        source: Source of the prompt
        model_version: Model version if known
        tags: List of tags for categorization
        prompt_text: The actual prompt text (for hash generation)
        
    Returns:
        PromptMetadata object
    """
    metadata = PromptMetadata(
        source=source,
        extraction_date=datetime.now().isoformat(),
        model_version=model_version,
        tags=tags or []
    )
    
    if prompt_text:
        metadata.hash_value = HashUtils.generate_prompt_hash(prompt_text)
        
        # Calculate confidence score based on prompt characteristics
        patterns = TextProcessor.detect_prompt_patterns(prompt_text)
        metadata.confidence_score = sum(patterns.values()) / len(patterns)
    
    return metadata


def export_prompt_collection(
    prompts: Dict[str, Any],
    output_path: Union[str, Path],
    include_metadata: bool = True,
    format: str = 'json'
) -> bool:
    """
    Export a collection of prompts to file.
    
    Args:
        prompts: Dictionary of prompts to export
        output_path: Output file path
        include_metadata: Whether to include metadata
        format: Export format ('json', 'txt', 'csv')
        
    Returns:
        True if successful, False otherwise
    """
    try:
        export_data = {
            'export_timestamp': datetime.now().isoformat(),
            'total