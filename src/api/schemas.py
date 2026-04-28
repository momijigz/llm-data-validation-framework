"""Pydantic schemas for API request/response models."""

from typing import Dict, List, Optional, Any, Set
from pydantic import BaseModel, Field
from enum import Enum


class AnonymizationMethodEnum(str, Enum):
    """Anonymization method options."""
    REDACT = "redact"
    HASH = "hash"
    MASK = "mask"
    SUBSTITUTE = "substitute"


class DetectorTypeEnum(str, Enum):
    """Detector type options."""
    REGEX = "regex"
    NER = "ner"
    ABAI = "abai"
    CASCADE_ENSEMBLE = "cascade_ensemble"


class PIITypeEnum(str, Enum):
    """PII type options."""
    EMAIL = "EMAIL"
    PHONE = "PHONE"
    SSN = "SSN"
    CREDIT_CARD = "CREDIT_CARD"
    IBAN = "IBAN"
    IP_V4 = "IP_V4"
    IP_V6 = "IP_V6"
    MAC_ADDRESS = "MAC_ADDRESS"
    PASSPORT = "PASSPORT"
    DATE_OF_BIRTH = "DATE_OF_BIRTH"
    VIN = "VIN"
    PERSON = "PERSON"
    LOCATION = "LOCATION"
    ORGANIZATION = "ORGANIZATION"
    DATE_CONTEXTUAL = "DATE_CONTEXTUAL"
    ADDRESS = "ADDRESS"


class DefaultActionEnum(str, Enum):
    """Default action options."""
    ANONYMIZE = "anonymize"
    REMOVE = "remove"
    FLAG = "flag"
    PASS = "pass"


class ToxicityPresetEnum(str, Enum):
    """Toxicity detection preset options."""
    LEXICAL_ONLY = "lexical_only"
    NUANCED = "nuanced"
    HATEBERT = "hatebert"
    CASCADE = "cascade"  # Full 3-stage cascade with early exit optimization


class ToxicityAnonymizationMethodEnum(str, Enum):
    """Toxicity anonymization method options."""
    REDACT = "redact"  # Replace with [REDACTED]
    MASK = "mask"  # Replace with asterisks (****)
    REMOVE = "remove"  # Remove toxic content entirely


class HashAlgorithmEnum(str, Enum):
    """Hash algorithm options for exact deduplication."""
    SHA256 = "sha256"
    XXHASH = "xxhash"


class NormalizationMethodEnum(str, Enum):
    """Normalization method options for deduplication."""
    NONE = "none"
    LOWERCASE = "lowercase"
    WHITESPACE = "whitespace"
    FULL = "full"


class DeduplicationTypeEnum(str, Enum):
    """Deduplication method type."""
    EXACT = "exact"
    FUZZY = "fuzzy"
    SEMANTIC = "semantic"
    CASCADE = "cascade"


class SimilarityMetricEnum(str, Enum):
    """Similarity metric for semantic deduplication."""
    COSINE = "cosine"
    EUCLIDEAN = "euclidean"
    DOT_PRODUCT = "dot_product"


class TokenizationMethodEnum(str, Enum):
    """Tokenization method for fuzzy deduplication."""
    WORDS = "words"
    NGRAMS = "ngrams"
    SHINGLES = "shingles"


class CascadeConfigSchema(BaseModel):
    """Cascade early exit configuration for toxicity detection."""
    enabled: bool = True
    skip_detoxify_if_clean: bool = True
    skip_hatebert_if_confident: bool = True
    detoxify_confidence_threshold: float = 0.85
    text_length_threshold: int = 5000
    always_run_hatebert_for_hate_speech: bool = True


class PIICascadeConfigSchema(BaseModel):
    """Cascade early exit configuration for PII detection."""
    enabled: bool = True
    early_exit: bool = True  # Enable early exit optimization
    spacy_confidence_threshold: float = 0.85


class ToxicityLevelEnum(str, Enum):
    """Toxicity severity levels."""
    NONE = "NONE"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    SEVERE = "SEVERE"


# --- Configuration Schemas ---

class AnonymizationConfigSchema(BaseModel):
    """Anonymization configuration."""
    enabled: bool = True
    default_method: AnonymizationMethodEnum = AnonymizationMethodEnum.REDACT
    hash_algorithm: str = "sha256"
    hash_salt: Optional[str] = None
    mask_char: str = "*"
    mask_visible_chars: int = 4
    mask_position: str = "end"
    redact_format: str = "[{type}_REDACTED]"


class ChecksumConfigSchema(BaseModel):
    """Checksum validation configuration."""
    enabled: bool = True
    luhn_check: bool = True
    iban_check: bool = True
    validation_pass_boost: float = 0.10
    validation_fail_penalty: float = 0.25


class ActionPolicySchema(BaseModel):
    """Action policy configuration."""
    default_action: DefaultActionEnum = DefaultActionEnum.ANONYMIZE
    high_risk_types: List[PIITypeEnum] = Field(
        default=[PIITypeEnum.SSN, PIITypeEnum.CREDIT_CARD, PIITypeEnum.PASSPORT]
    )
    high_risk_action: str = "anonymize"
    removal_threshold: int = 10
    confidence_threshold: float = 0.7
    flag_uncertain: bool = False


class ToxicityConfigSchema(BaseModel):
    """Content moderation (toxicity detection) configuration."""
    enabled: bool = False
    preset: ToxicityPresetEnum = ToxicityPresetEnum.LEXICAL_ONLY
    anonymization_method: ToxicityAnonymizationMethodEnum = ToxicityAnonymizationMethodEnum.REDACT
    device: str = Field(default="cpu", description="Device for ML models: cpu or cuda")
    cascade: CascadeConfigSchema = Field(default_factory=CascadeConfigSchema)


class FuzzyConfigSchema(BaseModel):
    """Fuzzy (MinHash) deduplication configuration."""
    num_perm: int = Field(default=128, ge=16, le=256, description="Number of permutations (16-256)")
    threshold: float = Field(default=0.8, ge=0.0, le=1.0, description="Similarity threshold (0.0-1.0)")
    tokenization: TokenizationMethodEnum = TokenizationMethodEnum.WORDS
    ngram_size: int = Field(default=3, ge=2, le=7, description="N-gram size for ngrams/shingles")


class SemanticConfigSchema(BaseModel):
    """Semantic deduplication configuration using sentence embeddings."""
    model_name: str = Field(default="paraphrase-MiniLM-L6-v2", description="Sentence-BERT model name")
    threshold: float = Field(default=0.55, ge=0.0, le=1.0, description="Cosine similarity threshold (0.0-1.0)")
    similarity_metric: SimilarityMetricEnum = SimilarityMetricEnum.COSINE
    use_gpu: bool = Field(default=True, description="Use GPU for embeddings (falls back to CPU if unavailable)")
    embedding_batch_size: int = Field(default=32, ge=1, le=256, description="Batch size for embedding computation")


class DeduplicationCascadeConfigSchema(BaseModel):
    """Cascade deduplication gating configuration."""
    exact_enabled: bool = Field(default=True, description="Run exact hash matching stage")
    fuzzy_enabled: bool = Field(default=True, description="Run fuzzy MinHash stage")
    semantic_enabled: bool = Field(default=True, description="Run semantic embedding stage")
    skip_fuzzy_if_exact_clean: bool = Field(default=False, description="Skip fuzzy if exact found no duplicates")
    skip_semantic_if_fuzzy_confident: bool = Field(default=True, description="Skip semantic if fuzzy was confident")
    fuzzy_confidence_threshold: float = Field(default=0.95, ge=0.0, le=1.0, description="Fuzzy confidence threshold to skip semantic")


class DeduplicationConfigSchema(BaseModel):
    """Deduplication configuration supporting exact, fuzzy, semantic, and cascade methods."""
    enabled: bool = False
    dedup_type: DeduplicationTypeEnum = DeduplicationTypeEnum.EXACT
    # Exact deduplication settings
    hash_algorithm: HashAlgorithmEnum = HashAlgorithmEnum.SHA256
    # Fuzzy deduplication settings
    fuzzy: FuzzyConfigSchema = Field(default_factory=FuzzyConfigSchema)
    # Semantic deduplication settings
    semantic: SemanticConfigSchema = Field(default_factory=SemanticConfigSchema)
    # Cascade settings
    cascade: DeduplicationCascadeConfigSchema = Field(default_factory=DeduplicationCascadeConfigSchema)
    # Shared settings
    normalization: NormalizationMethodEnum = NormalizationMethodEnum.FULL
    case_sensitive: bool = False
    ignore_whitespace: bool = True


class PIIConfigSchema(BaseModel):
    """PII detection configuration."""
    enabled: bool = True
    detector_type: DetectorTypeEnum = DetectorTypeEnum.CASCADE_ENSEMBLE
    min_confidence: float = 0.5
    enabled_types: Optional[List[PIITypeEnum]] = None
    anonymization: AnonymizationConfigSchema = Field(default_factory=AnonymizationConfigSchema)
    checksums: ChecksumConfigSchema = Field(default_factory=ChecksumConfigSchema)
    action_policy: ActionPolicySchema = Field(default_factory=ActionPolicySchema)
    cascade: PIICascadeConfigSchema = Field(default_factory=PIICascadeConfigSchema)
    preset: Optional[str] = None  # gdpr, ccpa, hipaa, high_recall, high_precision, cascade, cascade_fast, cascade_no_early_exit


class DataGovernanceConfigRequest(BaseModel):
    """
    Unified data governance configuration request.

    Combines PII detection, content moderation (toxicity), and deduplication settings
    into a single configuration schema.
    """
    name: str = "api_config"

    # PII Detection
    pii: PIIConfigSchema = Field(default_factory=PIIConfigSchema)

    # Content Moderation (Toxicity)
    toxicity: ToxicityConfigSchema = Field(default_factory=ToxicityConfigSchema)

    # Deduplication
    deduplication: DeduplicationConfigSchema = Field(default_factory=DeduplicationConfigSchema)

    class Config:
        json_schema_extra = {
            "example": {
                "name": "my_config",
                "pii": {
                    "enabled": True,
                    "detector_type": "cascade_ensemble",
                    "min_confidence": 0.5,
                    "preset": "gdpr",
                    "anonymization": {
                        "enabled": True,
                        "default_method": "redact"
                    }
                },
                "toxicity": {
                    "enabled": True,
                    "preset": "nuanced",
                    "anonymization_method": "redact"
                }
            }
        }


# Backwards compatibility alias
class PIIConfigRequest(BaseModel):
    """Full PII detection configuration request (legacy, use DataGovernanceConfigRequest)."""
    # Pipeline settings - default to cascade_ensemble for best coverage
    detector_type: DetectorTypeEnum = DetectorTypeEnum.CASCADE_ENSEMBLE

    # PII detector config
    name: str = "api_config"
    min_confidence: float = 0.5
    enabled_types: Optional[List[PIITypeEnum]] = None

    # PII Detection toggle
    pii_enabled: bool = True

    # Nested configs
    anonymization: AnonymizationConfigSchema = Field(default_factory=AnonymizationConfigSchema)
    checksums: ChecksumConfigSchema = Field(default_factory=ChecksumConfigSchema)
    action_policy: ActionPolicySchema = Field(default_factory=ActionPolicySchema)

    # Content moderation (toxicity detection)
    toxicity: ToxicityConfigSchema = Field(default_factory=ToxicityConfigSchema)

    # Deduplication
    deduplication: DeduplicationConfigSchema = Field(default_factory=DeduplicationConfigSchema)

    # Preset options (overrides individual settings if set)
    preset: Optional[str] = None  # gdpr, ccpa, hipaa, high_recall, high_precision

    class Config:
        json_schema_extra = {
            "example": {
                "detector_type": "cascade_ensemble",
                "min_confidence": 0.5,
                "preset": None,
                "anonymization": {
                    "enabled": True,
                    "default_method": "redact"
                },
                "action_policy": {
                    "default_action": "anonymize",
                    "high_risk_action": "anonymize"
                }
            }
        }


# --- Response Schemas ---

class PIIEntitySchema(BaseModel):
    """Detected PII entity."""
    text: str
    pii_type: str
    start: int
    end: int
    confidence: float
    detector: str
    context: str = ""
    validated: bool = False


class ToxicSpanSchema(BaseModel):
    """Detected toxic content span."""
    text: str
    toxicity_type: str
    start: int
    end: int
    confidence: float
    level: str
    category: Optional[str] = None


class ToxicityResultSchema(BaseModel):
    """Toxicity detection result for a record."""
    is_toxic: bool
    level: str
    confidence: float
    spans: List[ToxicSpanSchema] = []
    stages_run: List[int] = []  # [1], [1,2], or [1,2,3] indicating which cascade stages executed


class DeduplicationRecordResultSchema(BaseModel):
    """Deduplication result for a single record."""
    is_duplicate: bool
    duplicate_of: Optional[str] = None  # ID of the original record this is a duplicate of


class DuplicateGroupSchema(BaseModel):
    """Group of duplicate records."""
    group_id: str
    original_id: str  # The first/kept record ID
    original_text: str  # The text content
    duplicate_ids: List[str] = []  # IDs of duplicate records
    count: int = 1


class RecordResult(BaseModel):
    """Processing result for a single record."""
    id: str
    original_text: str
    action: str  # Overall combined action (most restrictive of pii_action + toxic_action)
    pii_action: Optional[str] = None  # Independent PII action: pass, anonymize, remove, flag
    toxic_action: Optional[str] = None  # Independent toxicity action: pass, anonymize, remove
    dedup_status: str = "unique"  # unique, duplicate
    deduplication: Optional[DeduplicationRecordResultSchema] = None
    # Stage 2 fields - only populated for non-duplicate records
    cleaned_text: Optional[str] = None  # Combined: both PII + toxicity applied
    pii_cleaned_text: Optional[str] = None  # Only PII anonymization applied
    toxic_cleaned_text: Optional[str] = None  # Only toxicity anonymization applied
    pii_status: Optional[str] = None  # clean, detected, anonymized, removed, flagged
    toxic_status: Optional[str] = None  # clean, detected, anonymized, removed
    pii_entities: Optional[List[PIIEntitySchema]] = None
    pii_count: Optional[int] = None
    toxicity: Optional[ToxicityResultSchema] = None
    duplicate_group_id: Optional[str] = None  # Hash or group identifier
    occurrence_count: Optional[int] = None
    similarity_score: Optional[float] = None  # For fuzzy/semantic deduplication

    class Config:
        # Exclude None fields so stage 2 fields don't appear for duplicate records
        json_encoders = {}

    def dict(self, **kwargs):
        kwargs.setdefault('exclude_none', True)
        return super().dict(**kwargs)


class ProcessingStats(BaseModel):
    """Processing statistics."""
    records_processed: int = 0
    records_clean: int = 0
    records_anonymized: int = 0
    records_removed: int = 0
    records_flagged: int = 0
    records_error: int = 0
    pii_detected: int = 0
    pii_by_type: Dict[str, int] = {}
    # Toxicity stats
    records_with_toxicity: int = 0
    toxicity_by_level: Dict[str, int] = {}
    # Deduplication stats
    records_deduplicated: int = 0
    duplicate_groups: int = 0
    dedup_method: Optional[str] = None


class ProcessingResponse(BaseModel):
    """Full processing response."""
    success: bool
    message: str
    stats: ProcessingStats
    results: List[RecordResult] = []
    config_used: Dict[str, Any] = {}
    duplicate_groups: List[DuplicateGroupSchema] = []  # Groups of duplicate records for Stage 1 display


class ProcessingRequest(BaseModel):
    """Request to process text records (legacy, use DataGovernanceRequest)."""
    records: List[Dict[str, Any]]
    config: PIIConfigRequest = Field(default_factory=PIIConfigRequest)


class DataGovernanceRequest(BaseModel):
    """Request to process text records with unified governance config."""
    records: List[Dict[str, Any]]
    config: DataGovernanceConfigRequest = Field(default_factory=DataGovernanceConfigRequest)


class DetectorStatusSchema(BaseModel):
    """Individual detector status."""
    name: str
    available: bool
    status: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    detectors: Optional[List[DetectorStatusSchema]] = None


class ConfigPresetsResponse(BaseModel):
    """Available configuration presets."""
    presets: List[str]
    pii_types: List[str]
    detector_types: List[str]
    anonymization_methods: List[str]
    toxicity_presets: List[str] = Field(default_factory=lambda: [e.value for e in ToxicityPresetEnum])
