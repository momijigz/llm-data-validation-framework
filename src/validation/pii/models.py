"""Data models for PII detection results."""

from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional

from .enums import PIIType


@dataclass
class PIIEntity:
    """
    A single detected PII entity.
    """
    text: str # The matched PII text
    pii_type: PIIType # Type of PII detected
    start: int # Start position in source text
    end: int # End position in source text
    confidence: float = 1.0 # Detection confidence (0.0 - 1.0)
    detector: str = "regex" # Which detector found it (regex, ner, ensemble)
    context: str = "" # Surrounding text for audit
    validated: bool = False  # Whether checksum validation passed
    votes: int = 0 # Number of detectors that agreed (for voting ensemble)
    voting_detectors: List[str] = field(default_factory=list) # List of detector names that voted for this entity
    individual_confidences: Dict[str, float] = field(default_factory=dict) # Confidence scores from each detector
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize for API response."""
        return {
            "text": self.text,
            "pii_type": self.pii_type.value,
            "start": self.start,
            "end": self.end,
            "confidence": self.confidence,
            "detector": self.detector,
            "context": self.context,
            "validated": self.validated,
            "votes": self.votes,
            "voting_detectors": self.voting_detectors,
            "individual_confidences": self.individual_confidences,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PIIEntity':
        """Create from dictionary."""
        data = data.copy()
        if 'pii_type' in data and isinstance(data['pii_type'], str):
            data['pii_type'] = PIIType(data['pii_type'])
        return cls(**data)
    
    def __len__(self) -> int:
        """Length of matched text."""
        return len(self.text)


@dataclass
class AnonymizationResult:
    """
    Result of anonymization operation.
    
    Attributes:
        original_text: Original text (if audit enabled)
        anonymized_text: Text with PII replaced
        entities_processed: Number of entities anonymized
        method_used: Count per anonymization method
    """
    original_text: str
    anonymized_text: str
    entities_processed: int
    method_used: Dict[str, int] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize for API response."""
        return {
            "original_length": len(self.original_text),
            "anonymized_length": len(self.anonymized_text),
            "entities_processed": self.entities_processed,
            "method_used": self.method_used,
        }


@dataclass
class DetectionResult:
    """
    Complete result from detection pipeline.
    
    Attributes:
        text: Source text (if audit enabled)
        entities: List of detected PIIEntity objects
        anonymized_text: Anonymized version (if enabled)
        stats: Detection statistics
    """
    text: str
    entities: List[PIIEntity]
    anonymized_text: Optional[str] = None
    stats: Dict[str, Any] = field(default_factory=dict)
    
    @property
    def has_pii(self) -> bool:
        """Whether any PII was detected."""
        return len(self.entities) > 0
    
    @property
    def pii_count(self) -> int:
        """Number of PII entities detected."""
        return len(self.entities)
    
    @property
    def pii_types_found(self) -> List[PIIType]:
        """Unique PII types detected."""
        return list(set(e.pii_type for e in self.entities))
    
    def get_entities_by_type(self, pii_type: PIIType) -> List[PIIEntity]:
        """Filter entities by type."""
        return [e for e in self.entities if e.pii_type == pii_type]
    
    def get_high_confidence_entities(self, threshold: float = 0.8) -> List[PIIEntity]:
        """Filter entities by confidence threshold."""
        return [e for e in self.entities if e.confidence >= threshold]
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize for API response."""
        return {
            "has_pii": self.has_pii,
            "pii_count": self.pii_count,
            "pii_types_found": [t.value for t in self.pii_types_found],
            "entities": [e.to_dict() for e in self.entities],
            "anonymized_text": self.anonymized_text,
            "stats": self.stats,
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'DetectionResult':
        """Create from dictionary."""
        data = data.copy()
        if 'entities' in data:
            data['entities'] = [
                PIIEntity.from_dict(e) if isinstance(e, dict) else e
                for e in data['entities']
            ]
        # Remove computed properties
        data.pop('has_pii', None)
        data.pop('pii_count', None)
        data.pop('pii_types_found', None)
        return cls(**data)
    
    def __len__(self) -> int:
        """Number of entities."""
        return len(self.entities)
    
    def __bool__(self) -> bool:
        """True if PII detected."""
        return self.has_pii