"""Pipeline configuration."""

from dataclasses import dataclass, field
from typing import Dict, Set, Optional, Any
from enum import Enum

from validation.pii.enums import PIIType
from validation.pii.config import PIIDetectorConfig


class ActionTrigger(Enum):
    """When to trigger an action."""
    ANY_PII = "any_pii"                    # Any PII detected
    HIGH_RISK_PII = "high_risk_pii"        # SSN, Credit Card, etc.
    PII_COUNT_THRESHOLD = "pii_count"      # More than N PII entities
    CONFIDENCE_THRESHOLD = "confidence"    # Above confidence level


@dataclass
class ActionPolicy:
    """
    Policy for handling detected PII.
    
    Defines what action to take based on detection results.
    """
    # Default action when PII is found
    default_action: str = "anonymize"  # anonymize, remove, flag, pass
    
    # High-risk PII types that trigger removal
    high_risk_types: Set[PIIType] = field(default_factory=lambda: {
        PIIType.SSN,
        PIIType.CREDIT_CARD,
        PIIType.PASSPORT,
    })
    
    # Action for high-risk PII
    high_risk_action: str = "anonymize"  # or "remove"
    
    # Threshold for removal (if exceeded, remove record)
    removal_threshold: int = 10  # Remove if > 10 PII entities
    
    # Confidence threshold for action
    confidence_threshold: float = 0.7
    
    # Flag for human review instead of auto-action
    flag_uncertain: bool = False  # Flag if confidence < threshold
    
    # Types to ignore (don't trigger any action)
    ignore_types: Set[PIIType] = field(default_factory=set)


@dataclass
class PipelineConfig:
    """
    Master configuration for the data processing pipeline.
    """
    # Pipeline metadata
    name: str = "default_pipeline"
    version: str = "1.0.0"
    
    # Detector configuration
    detector_type: str = "cascade_ensemble"  # regex, ner, abai, cascade_ensemble
    pii_config: PIIDetectorConfig = field(default_factory=PIIDetectorConfig)
    
    # Action policy
    action_policy: ActionPolicy = field(default_factory=ActionPolicy)
    
    # Processing options
    batch_size: int = 100
    max_workers: int = 1
    
    # Output options
    include_removed_in_audit: bool = True
    include_original_text_in_audit: bool = False
    
    # Streaming options
    stream_mode: bool = True  # Process record-by-record
    
    @classmethod
    def gdpr_pipeline(cls) -> 'PipelineConfig':
        """GDPR-compliant pipeline configuration."""
        return cls(
            name="gdpr_pipeline",
            detector_type="cascade_ensemble",
            pii_config=PIIDetectorConfig.gdpr_preset(),
            action_policy=ActionPolicy(
                default_action="anonymize",
                high_risk_action="anonymize",
                confidence_threshold=0.7,
            ),
            include_original_text_in_audit=False,  # GDPR: minimize data
        )
    
    @classmethod
    def strict_pipeline(cls) -> 'PipelineConfig':
        """Strict pipeline - remove any record with PII."""
        return cls(
            name="strict_pipeline",
            detector_type="cascade_ensemble",
            pii_config=PIIDetectorConfig.high_recall(),
            action_policy=ActionPolicy(
                default_action="remove",
                high_risk_action="remove",
                removal_threshold=1,  # Remove on first PII
            ),
        )
    
    @classmethod
    def permissive_pipeline(cls) -> 'PipelineConfig':
        """Permissive pipeline - only anonymize high-risk PII."""
        return cls(
            name="permissive_pipeline",
            detector_type="regex",  # Faster, structured PII only
            pii_config=PIIDetectorConfig.high_precision(),
            action_policy=ActionPolicy(
                default_action="pass",
                high_risk_action="anonymize",
                high_risk_types={PIIType.SSN, PIIType.CREDIT_CARD},
            ),
        )