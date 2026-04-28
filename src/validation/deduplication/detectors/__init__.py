"""Deduplication detector implementations."""

from .base import BaseDeduplicator
from .exact import ExactDeduplicator
from .fuzzy import MinHashDeduplicator
from .semantic import SemanticDeduplicator
from .cascade import CascadeDeduplicator

__all__ = [
    "BaseDeduplicator",
    "ExactDeduplicator",
    "MinHashDeduplicator",
    "SemanticDeduplicator",
    "CascadeDeduplicator",
]
