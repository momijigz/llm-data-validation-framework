"""Validation module exports."""

from .base import (
    BaseAuditConfig,
    BasePerformanceConfig,
    BaseValidatorConfig,
    BaseValidator,
)

# Deduplication exports
from .deduplication import (
    DeduplicationConfig,
    DuplicateRecord,
    DeduplicationResult,
    BaseDeduplicator,
    ExactDeduplicator,
)

__all__ = [
    # Base
    "BaseAuditConfig",
    "BasePerformanceConfig",
    "BaseValidatorConfig",
    "BaseValidator",
    # Deduplication
    "DeduplicationConfig",
    "DuplicateRecord",
    "DeduplicationResult",
    "BaseDeduplicator",
    "ExactDeduplicator",
]