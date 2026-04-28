"""PII Detector configuration."""

from dataclasses import dataclass, field
from typing import Dict, Set, Optional, Any, List
from validation.base import (
    BaseValidatorConfig,
    BaseAuditConfig,
    BasePerformanceConfig,
)
from .enums import PIIType, AnonymizationMethod


@dataclass
class AnonymizationConfig:
    """Anonymization settings."""
    # Whether to anonymize detected PII
    enabled: bool = True
    # Default anonymization method
    default_method: AnonymizationMethod = AnonymizationMethod.REDACT
    # Override method per PII type
    type_methods: Dict[PIIType, AnonymizationMethod] = field(default_factory=dict)
    # Hash algorithm (sha256, sha512, md5)
    hash_algorithm: str = "sha256"
    # Salt for consistent hashing
    hash_salt: Optional[str] = None
    # Character for masking
    mask_char: str = "*"
    # Characters to leave visible
    mask_visible_chars: int = 4
    # Where to show visible chars (start, end, middle)
    mask_position: str = "end"
    # Template for redaction placeholder
    redact_format: str = "[{type}_REDACTED]"
    
    def get_method(self, pii_type: PIIType) -> AnonymizationMethod:
        """Get anonymization method for a PII type."""
        return self.type_methods.get(pii_type, self.default_method)


@dataclass
class ChecksumConfig:
    """Checksum validation settings."""
    # Enable checksum validation
    enabled: bool = True
    # Validate credit cards with Luhn algorithm
    luhn_check: bool = True
    # Validate IBAN with mod-97
    iban_check: bool = True
    # Confidence boost on validation pass
    validation_pass_boost: float = 0.10
    # Confidence penalty on validation fail
    validation_fail_penalty: float = 0.25

@dataclass
class NERConfig:
    """NER detector settings."""
    # NER backend ("spacy" or "transformers")
    backend: str = "spacy"
    # Model name/path (None = use default)
    model: Optional[str] = None
    # Minimum NER confidence
    confidence_threshold: float = 0.7
    # Enable NER detection
    enabled: bool = True


@dataclass
class CascadeConfig:
    """
    Cascade detection settings for early-exit optimization.

    The cascade runs detectors in stages (regex → spaCy → ab-ai) and can
    skip expensive transformer stages when earlier stages provide sufficient
    confidence.
    """
    # Use cascade mode instead of parallel voting
    enabled: bool = False
    # Enable early exit optimization (skip later stages when confident)
    # When False, all stages run regardless of confidence
    early_exit: bool = True
    # Confidence above which spaCy is trusted alone (skips ab-ai Stage 3)
    spacy_confidence_threshold: float = 0.85


@dataclass
class PIIDetectorConfig(BaseValidatorConfig):
    """Configuration for PII detectors."""
    # Configuration name
    name: str = "pii_detector"
    # Set of PIIType to detect
    enabled_types: Set[PIIType] = field(default_factory=lambda: set(PIIType))
    # Remove overlapping detections
    resolve_overlaps: bool = True
    # Case-sensitive pattern matching
    case_sensitive: bool = False
    # Safety limit per text
    max_entities_per_text: int = 1000
    # Anonymization settings
    anonymization: AnonymizationConfig = field(default_factory=AnonymizationConfig)
    # Checksum validation settings
    checksums: ChecksumConfig = field(default_factory=ChecksumConfig)
    # NER detector settings
    ner: NERConfig = field(default_factory=NERConfig)
    # Cascade detection settings
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    # Per-type confidence thresholds (overrides min_confidence for specific types)
    type_confidence_thresholds: Dict[PIIType, float] = field(default_factory=dict)

    def get_min_confidence(self, pii_type: PIIType) -> float:
        """Get confidence threshold for a specific PII type.

        Returns the per-type threshold if configured, otherwise the global min_confidence.
        """
        return self.type_confidence_thresholds.get(pii_type, self.min_confidence)
    
    def validate(self) -> List[str]:
        """Validate PII-specific configuration."""
        errors = super().validate()
        
        if self.anonymization.mask_visible_chars < 0:
            errors.append("mask_visible_chars must be non-negative")
        
        if self.anonymization.mask_position not in ("start", "end", "middle"):
            errors.append("mask_position must be 'start', 'end', or 'middle'")
        
        if self.max_entities_per_text < 1:
            errors.append("max_entities_per_text must be at least 1")
        
        if self.anonymization.hash_algorithm not in ("sha256", "sha512", "md5"):
            errors.append("hash_algorithm must be sha256, sha512, or md5")
        
        return errors
    
    # =========================================================================
    # PRESETS
    # =========================================================================

    @classmethod
    def gdpr_preset(cls) -> 'PIIDetectorConfig':
        """
        GDPR-compliant configuration (EU).

        Features:
            - EU-relevant PII types + PERSON for name detection
            - Hash anonymization (pseudonymization)
            - Higher confidence threshold
            - Cascade ensemble for maximum recall
        """
        return cls(
            name="gdpr",
            min_confidence=0.7,
            enabled_types={
                PIIType.EMAIL,
                PIIType.PHONE,
                PIIType.IBAN,
                PIIType.CREDIT_CARD,
                PIIType.IP_V4,
                PIIType.IP_V6,
                PIIType.PASSPORT,
                PIIType.DATE_OF_BIRTH,
                PIIType.MAC_ADDRESS,
                PIIType.PERSON,
            },
            anonymization=AnonymizationConfig(
                default_method=AnonymizationMethod.HASH,
                hash_salt="gdpr-salt",
            ),
            audit=BaseAuditConfig(context_chars=100),
        )
    
    @classmethod
    def ccpa_preset(cls) -> 'PIIDetectorConfig':
        """
        CCPA-compliant configuration (California/US).

        Features:
            - US PII types + PERSON for name detection
            - Redaction anonymization
            - Standard confidence threshold
            - Cascade ensemble for maximum recall
        """
        return cls(
            name="ccpa",
            min_confidence=0.6,
            enabled_types={
                PIIType.EMAIL,
                PIIType.PHONE,
                PIIType.SSN,
                PIIType.CREDIT_CARD,
                PIIType.IP_V4,
                PIIType.IP_V6,
                PIIType.PASSPORT,
                PIIType.DATE_OF_BIRTH,
                PIIType.VIN,
                PIIType.PERSON,
            },
            anonymization=AnonymizationConfig(
                default_method=AnonymizationMethod.REDACT,
            ),
        )

    @classmethod
    def hipaa_preset(cls) -> 'PIIDetectorConfig':
        """
        HIPAA-compliant configuration (US Healthcare).

        Features:
            - PHI-relevant PII types only
            - Hash anonymization with salt
            - High confidence threshold
            - No context capture (privacy)
        """
        return cls(
            name="hipaa",
            min_confidence=0.8,
            enabled_types={
                PIIType.PERSON,
                PIIType.EMAIL,
                PIIType.PHONE,
                PIIType.SSN,
                PIIType.DATE_OF_BIRTH,
                PIIType.IP_V4,
                PIIType.IP_V6,
            },
            anonymization=AnonymizationConfig(
                default_method=AnonymizationMethod.HASH,
                hash_salt="hipaa-salt",
            ),
            audit=BaseAuditConfig(
                context_chars=0,
                include_context=False,
            ),
        )
    
    @classmethod
    def high_recall(cls) -> 'PIIDetectorConfig':
        """
        High recall configuration.
        
        Features:
            - All PII types
            - Low confidence threshold
            - Reduced validation penalty
        """
        return cls(
            name="high_recall",
            min_confidence=0.3,
            enabled_types=set(PIIType),
            checksums=ChecksumConfig(validation_fail_penalty=0.10),
        )
    
    @classmethod
    def high_precision(cls) -> 'PIIDetectorConfig':
        """
        High precision configuration.

        Features:
            - All PII types
            - High confidence threshold
            - Increased validation penalty
        """
        return cls(
            name="high_precision",
            min_confidence=0.85,
            enabled_types=set(PIIType),
            checksums=ChecksumConfig(validation_fail_penalty=0.40),
        )

    @classmethod
    def cascade_preset(cls) -> 'PIIDetectorConfig':
        """
        Cascade detection with balanced early-exit.

        Features:
            - 3-stage cascade: regex → spaCy → ab-ai
            - Early exit enabled for performance optimization
            - Full pipeline for high-risk PII (SSN, credit cards)
        """
        return cls(
            name="cascade",
            cascade=CascadeConfig(
                enabled=True,
                early_exit=True,
                spacy_confidence_threshold=0.85,
            ),
        )

    @classmethod
    def cascade_fast_preset(cls) -> 'PIIDetectorConfig':
        """
        Aggressive cascade with maximum early-exit.

        Use for high-throughput scenarios where some recall loss is acceptable.

        Features:
            - Early exit enabled with aggressive thresholds
            - Lower spaCy confidence threshold (0.7)
            - Smaller text complexity threshold (2000 chars)
            - Maximum throughput, slight recall trade-off
        """
        return cls(
            name="cascade_fast",
            cascade=CascadeConfig(
                enabled=True,
                early_exit=True,
                spacy_confidence_threshold=0.7,
            ),
        )

    @classmethod
    def cascade_no_early_exit_preset(cls) -> 'PIIDetectorConfig':
        """
        Cascade detection without early-exit (maximum accuracy).

        Use when you need highest accuracy and recall, running all detectors
        regardless of intermediate confidence scores.

        Features:
            - 3-stage cascade: regex → spaCy → ab-ai
            - Early exit DISABLED - all stages always run
            - All entities go through voting for combined confidence
            - Best for high-stakes PII detection where recall is critical
        """
        return cls(
            name="cascade_no_early_exit",
            cascade=CascadeConfig(
                enabled=True,
                early_exit=False,
                spacy_confidence_threshold=0.85,
            ),
        )

    # =========================================================================
    # SERIALIZATION
    # =========================================================================
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'PIIDetectorConfig':
        """Create config from dictionary (API request)."""
        # Parse enabled_types
        if 'enabled_types' in data:
            data['enabled_types'] = {
                PIIType(t) if isinstance(t, str) else t
                for t in data['enabled_types']
            }
        
        # Parse anonymization
        if 'anonymization' in data and isinstance(data['anonymization'], dict):
            anon = data['anonymization']
            
            if 'default_method' in anon:
                anon['default_method'] = AnonymizationMethod(anon['default_method'])
            
            if 'type_methods' in anon:
                anon['type_methods'] = {
                    PIIType(k): AnonymizationMethod(v)
                    for k, v in anon['type_methods'].items()
                }
            
            data['anonymization'] = AnonymizationConfig(**anon)
        
        # Parse checksums
        if 'checksums' in data and isinstance(data['checksums'], dict):
            data['checksums'] = ChecksumConfig(**data['checksums'])
        
        # Parse base configs
        if 'audit' in data and isinstance(data['audit'], dict):
            data['audit'] = BaseAuditConfig(**data['audit'])
        
        if 'performance' in data and isinstance(data['performance'], dict):
            data['performance'] = BasePerformanceConfig(**data['performance'])
        
        # Parse NER config
        if 'ner' in data and isinstance(data['ner'], dict):
            data['ner'] = NERConfig(**data['ner'])

        # Parse Cascade config
        if 'cascade' in data and isinstance(data['cascade'], dict):
            data['cascade'] = CascadeConfig(**data['cascade'])

        # Parse per-type confidence thresholds
        if 'type_confidence_thresholds' in data and isinstance(data['type_confidence_thresholds'], dict):
            data['type_confidence_thresholds'] = {
                PIIType(k) if isinstance(k, str) else k: float(v)
                for k, v in data['type_confidence_thresholds'].items()
            }

        return cls(**data)