"""Data models for the processing pipeline."""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from enum import Enum


class RecordAction(Enum):
    """Action to take on a record."""
    PASS = "pass"              # Keep as-is (no PII found)
    ANONYMIZE = "anonymize"    # Replace PII, keep record
    REMOVE = "remove"          # Drop entire record
    FLAG = "flag"              # Mark for human review


class RecordStatus(Enum):
    """Processing status of a record."""
    PENDING = "pending"
    PROCESSED = "processed"
    REMOVED = "removed"
    FLAGGED = "flagged"
    ERROR = "error"


@dataclass
class DataRecord:
    """
    Single record in the pipeline.
    
    Attributes:
        id: Unique record identifier
        text: Raw text content
        metadata: Original metadata from source
        source: Source file/dataset name
    """
    id: str
    text: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source: str = ""
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "metadata": self.metadata,
            "source": self.source,
        }


@dataclass
class ProcessedRecord:
    """
    Record after processing through the pipeline.
    
    Attributes:
        original: Original DataRecord
        cleaned_text: Text after PII removal/anonymization
        action: Action taken on the record
        status: Processing status
        detections: All detected issues (PII, toxicity, etc.)
        audit: Audit trail of processing steps
    """
    original: DataRecord
    cleaned_text: str
    action: RecordAction
    status: RecordStatus
    detections: Dict[str, List[Any]] = field(default_factory=dict)
    audit: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def id(self) -> str:
        return self.original.id
    
    @property
    def was_modified(self) -> bool:
        return self.original.text != self.cleaned_text
    
    @property
    def was_removed(self) -> bool:
        return self.action == RecordAction.REMOVE
    
    @property
    def pii_count(self) -> int:
        return len(self.detections.get("pii", []))
    
    def to_output_dict(self) -> Dict[str, Any]:
        """Format for output (training data)."""
        return {
            "id": self.id,
            "text": self.cleaned_text,
            "metadata": {
                **self.original.metadata,
                "_governance": {
                    "action": self.action.value,
                    "pii_detected": self.pii_count,
                    "modified": self.was_modified,
                }
            }
        }
    
    def to_audit_dict(self) -> Dict[str, Any]:
        """Format for audit logging."""
        return {
            "id": self.id,
            "source": self.original.source,
            "action": self.action.value,
            "status": self.status.value,
            "detections": {
                k: [e.to_dict() if hasattr(e, 'to_dict') else e for e in v]
                for k, v in self.detections.items()
            },
            "audit": self.audit,
        }