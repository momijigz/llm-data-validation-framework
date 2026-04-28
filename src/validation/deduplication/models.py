"""Data models for deduplication detection."""

from dataclasses import dataclass, field
from typing import Dict, Any, Optional, List


@dataclass
class DuplicateRecord:
    """
    Represents a duplicate detection for a single record.

    Attributes:
        record_id: Identifier of the record
        content_hash: Hash of the (normalized) content
        is_duplicate: Whether this record is a duplicate
        original_id: ID of the first occurrence (if duplicate)
        occurrence_count: How many times this content has been seen
        text_preview: Preview of the text (first N chars)
    """
    record_id: str
    content_hash: str
    is_duplicate: bool
    original_id: Optional[str] = None
    occurrence_count: int = 1
    text_preview: Optional[str] = None
    similarity_score: Optional[float] = None

    @property
    def is_original(self) -> bool:
        """True if this is the first occurrence."""
        return not self.is_duplicate


@dataclass
class DeduplicationResult:
    """
    Result of deduplication processing.

    Attributes:
        total_records: Total number of records processed
        unique_records: Number of unique records
        duplicate_records: Number of duplicate records
        duplicates: List of duplicate records with details
        duplicate_rate: Percentage of duplicates (0-100)
        stats: Processing statistics
    """
    total_records: int
    unique_records: int
    duplicate_records: int
    duplicates: List[DuplicateRecord] = field(default_factory=list)
    stats: Dict[str, Any] = field(default_factory=dict)

    @property
    def duplicate_rate(self) -> float:
        """Fraction of records that are duplicates (0.0-1.0)."""
        if self.total_records == 0:
            return 0.0
        return self.duplicate_records / self.total_records

    @property
    def has_duplicates(self) -> bool:
        """True if any duplicates were found."""
        return self.duplicate_records > 0

    def get_duplicate_ids(self) -> List[str]:
        """Get list of record IDs that are duplicates."""
        return [d.record_id for d in self.duplicates if d.is_duplicate]

    def get_original_ids(self) -> List[str]:
        """Get list of record IDs that are originals (first occurrences)."""
        return [d.record_id for d in self.duplicates if d.is_original]

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "total_records": self.total_records,
            "unique_records": self.unique_records,
            "duplicate_records": self.duplicate_records,
            "duplicate_rate": round(self.duplicate_rate, 2),
            "duplicates": [
                {
                    "record_id": d.record_id,
                    "content_hash": d.content_hash,
                    "is_duplicate": d.is_duplicate,
                    "original_id": d.original_id,
                    "occurrence_count": d.occurrence_count,
                }
                for d in self.duplicates
            ],
            "stats": self.stats,
        }


@dataclass
class DeduplicationBatchResult:
    """
    Result of batch deduplication with filtering support.

    Attributes:
        result: Core deduplication result
        kept_ids: IDs of records to keep (originals)
        removed_ids: IDs of records to remove (duplicates)
        hash_to_ids: Mapping from hash to all record IDs with that hash
    """
    result: DeduplicationResult
    kept_ids: List[str] = field(default_factory=list)
    removed_ids: List[str] = field(default_factory=list)
    hash_to_ids: Dict[str, List[str]] = field(default_factory=dict)

    def get_records_to_keep(self) -> List[str]:
        """Get IDs of records that should be kept."""
        return self.kept_ids

    def get_records_to_remove(self) -> List[str]:
        """Get IDs of records that should be removed."""
        return self.removed_ids

    def get_duplicate_groups(self) -> Dict[str, List[str]]:
        """Get groups of duplicate records by their hash."""
        return {
            hash_val: ids
            for hash_val, ids in self.hash_to_ids.items()
            if len(ids) > 1
        }
