"""Deduplication module for detecting and removing duplicate content."""

from .config import DeduplicationConfig
from .models import DuplicateRecord, DeduplicationResult
from .detectors.base import BaseDeduplicator
from .detectors.exact import ExactDeduplicator

__all__ = [
    # Config
    "DeduplicationConfig",
    # Models
    "DuplicateRecord",
    "DeduplicationResult",
    # Detectors
    "BaseDeduplicator",
    "ExactDeduplicator",
]
