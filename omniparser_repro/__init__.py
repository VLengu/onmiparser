"""
OmniParser Reproduction — 从零复现微软 OmniParser

A functional reproduction of Microsoft's OmniParser for GUI screen parsing.
Detects UI elements, extracts text, and produces structured output for LLM agents.
"""

from .omniparser import OmniParser
from .config import OmniParserConfig

__version__ = "0.1.0"
__all__ = ["OmniParser", "OmniParserConfig"]
