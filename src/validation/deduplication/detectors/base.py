"""Base class for deduplication detectors."""

from abc import abstractmethod
from typing import List, Dict, Any, Tuple, Optional

from validation.base import BaseValidator
from validation.deduplication.config import DeduplicationConfig, NormalizationMethod
from validation.deduplication.models import (
    DuplicateRecord,
    DeduplicationResult,
    DeduplicationBatchResult,
)


class BaseDeduplicator(BaseValidator[DuplicateRecord, DeduplicationResult]):
    """
    Abstract base class for deduplication detectors.

    Provides:
        - Text normalization
        - Hash computation interface
        - Batch processing with duplicate tracking
        - Statistics tracking

    Subclasses must implement:
        - compute_hash(): Generate hash for normalized text
        - _reset_stats(): Initialize statistics

    Subclasses:
        - ExactDeduplicator: SHA-256 hash-based exact matching
        - MinHashDeduplicator: Near-duplicate detection (future)
        - SimHashDeduplicator: Similarity-based detection (future)
    """

    def __init__(self, config: DeduplicationConfig = None):
        """
        Initialize deduplicator.

        Args:
            config: Deduplication configuration (uses defaults if None)
        """
        self.config = config or DeduplicationConfig()
        self._stats: Dict[str, Any] = {}
        self._hash_index: Dict[str, str] = {}  # hash -> first record_id
        self._hash_counts: Dict[str, int] = {}  # hash -> occurrence count
        self._reset_stats()

    # =========================================================================
    # ABSTRACT METHODS
    # =========================================================================

    @abstractmethod
    def compute_hash(self, text: str) -> str:
        """
        Compute hash for text content.

        Args:
            text: Normalized text to hash

        Returns:
            Hash string
        """
        pass

    # =========================================================================
    # NORMALIZATION
    # =========================================================================

    def normalize(self, text: str) -> str:
        """
        Normalize text before hashing.

        Args:
            text: Raw input text

        Returns:
            Normalized text
        """
        if not text:
            return ""

        normalized = text

        method = self.config.normalization

        if method == NormalizationMethod.NONE:
            return normalized

        if method in (NormalizationMethod.LOWERCASE, NormalizationMethod.FULL):
            if not self.config.case_sensitive:
                normalized = normalized.lower()

        if method in (NormalizationMethod.WHITESPACE, NormalizationMethod.FULL):
            if self.config.ignore_whitespace:
                # Normalize all whitespace to single spaces
                import re
                normalized = re.sub(r'\s+', ' ', normalized).strip()

        return normalized

    # =========================================================================
    # DETECTION
    # =========================================================================

    def detect(self, text: str) -> List[DuplicateRecord]:
        """
        Check if text is a duplicate.

        Note: For single text detection, this checks against the internal
        hash index. Use process_batch() for batch deduplication.

        Args:
            text: Input text to check

        Returns:
            List with single DuplicateRecord
        """
        if not text:
            return []

        self._stats['texts_processed'] += 1

        normalized = self.normalize(text)
        content_hash = self.compute_hash(normalized)

        # Check if we've seen this hash before
        is_duplicate = content_hash in self._hash_index
        original_id = self._hash_index.get(content_hash)

        # Update counts
        self._hash_counts[content_hash] = self._hash_counts.get(content_hash, 0) + 1
        occurrence_count = self._hash_counts[content_hash]

        # Generate record ID for single detection
        record_id = f"record_{self._stats['texts_processed']}"

        # Store first occurrence
        if not is_duplicate:
            self._hash_index[content_hash] = record_id
            self._stats['unique_count'] += 1
        else:
            self._stats['duplicate_count'] += 1

        record = DuplicateRecord(
            record_id=record_id,
            content_hash=content_hash if self.config.include_hash_in_result else "",
            is_duplicate=is_duplicate,
            original_id=original_id,
            occurrence_count=occurrence_count,
            text_preview=text[:100] if self.config.audit.include_context else None,
        )

        return [record]

    def process(self, text: str) -> DeduplicationResult:
        """
        Process single text for deduplication.

        Args:
            text: Input text to check

        Returns:
            DeduplicationResult with duplicate status
        """
        records = self.detect(text)

        return DeduplicationResult(
            total_records=1,
            unique_records=0 if records and records[0].is_duplicate else 1,
            duplicate_records=1 if records and records[0].is_duplicate else 0,
            duplicates=records,
            stats=self.get_stats(),
        )

    # =========================================================================
    # BATCH PROCESSING
    # =========================================================================

    def process_batch(
        self,
        records: List[Tuple[str, str]],
        reset_index: bool = True
    ) -> DeduplicationBatchResult:
        """
        Process batch of records for deduplication.

        Args:
            records: List of (record_id, text) tuples
            reset_index: Whether to reset hash index before processing

        Returns:
            DeduplicationBatchResult with full analysis
        """
        if reset_index:
            self.reset_index()

        duplicates: List[DuplicateRecord] = []
        hash_to_ids: Dict[str, List[str]] = {}
        kept_ids: List[str] = []
        removed_ids: List[str] = []

        for record_id, text in records:
            self._stats['texts_processed'] += 1

            if not text:
                continue

            normalized = self.normalize(text)
            content_hash = self.compute_hash(normalized)

            # Track hash -> record mappings
            if content_hash not in hash_to_ids:
                hash_to_ids[content_hash] = []
            hash_to_ids[content_hash].append(record_id)

            # Check for duplicate
            is_duplicate = content_hash in self._hash_index
            original_id = self._hash_index.get(content_hash)

            # Update counts
            self._hash_counts[content_hash] = self._hash_counts.get(content_hash, 0) + 1

            if not is_duplicate:
                # First occurrence
                self._hash_index[content_hash] = record_id
                self._stats['unique_count'] += 1
                kept_ids.append(record_id)
            else:
                # Duplicate
                self._stats['duplicate_count'] += 1
                removed_ids.append(record_id)

            record = DuplicateRecord(
                record_id=record_id,
                content_hash=content_hash if self.config.include_hash_in_result else "",
                is_duplicate=is_duplicate,
                original_id=original_id,
                occurrence_count=0,  # Will be updated in second pass below
                text_preview=text[:100] if self.config.audit.include_context else None,
                similarity_score=1.0 if is_duplicate else None,
            )
            duplicates.append((content_hash, record))

        # Second pass: update all records with the final occurrence count
        final_duplicates = []
        for content_hash, record in duplicates:
            record.occurrence_count = self._hash_counts[content_hash]
            final_duplicates.append(record)

        result = DeduplicationResult(
            total_records=len(records),
            unique_records=len(kept_ids),
            duplicate_records=len(removed_ids),
            duplicates=final_duplicates,
            stats=self.get_stats(),
        )

        return DeduplicationBatchResult(
            result=result,
            kept_ids=kept_ids,
            removed_ids=removed_ids,
            hash_to_ids=hash_to_ids,
        )

    def is_duplicate(self, text: str) -> bool:
        """
        Quick check if text is a duplicate.

        Args:
            text: Text to check

        Returns:
            True if duplicate, False otherwise
        """
        if not text:
            return False

        normalized = self.normalize(text)
        content_hash = self.compute_hash(normalized)
        return content_hash in self._hash_index

    def get_hash(self, text: str) -> str:
        """
        Get hash for text without updating index.

        Args:
            text: Text to hash

        Returns:
            Hash string
        """
        normalized = self.normalize(text)
        return self.compute_hash(normalized)

    # =========================================================================
    # INDEX MANAGEMENT
    # =========================================================================

    def reset_index(self) -> None:
        """Clear the hash index."""
        self._hash_index.clear()
        self._hash_counts.clear()

    def get_index_size(self) -> int:
        """Get number of unique hashes in index."""
        return len(self._hash_index)

    def add_to_index(self, record_id: str, text: str) -> str:
        """
        Add record to index without duplicate checking.

        Args:
            record_id: Record identifier
            text: Text content

        Returns:
            Content hash
        """
        normalized = self.normalize(text)
        content_hash = self.compute_hash(normalized)

        if content_hash not in self._hash_index:
            self._hash_index[content_hash] = record_id

        self._hash_counts[content_hash] = self._hash_counts.get(content_hash, 0) + 1

        return content_hash

    # =========================================================================
    # STATISTICS
    # =========================================================================

    def _reset_stats(self) -> None:
        """Reset statistics counters."""
        self._stats = {
            'texts_processed': 0,
            'unique_count': 0,
            'duplicate_count': 0,
            'index_size': 0,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        stats = self._stats.copy()
        stats['index_size'] = self.get_index_size()
        return stats
