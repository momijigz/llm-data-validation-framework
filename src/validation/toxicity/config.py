"""Toxicity Detector configuration."""

from dataclasses import dataclass, field
from typing import Dict, Set, Optional, Any, List

from validation.base import (
    BaseValidatorConfig,
    BaseAuditConfig,
    BasePerformanceConfig,
)
from .enums import (
    ToxicityType,
    ToxicityLevel,
    ToxicityAction,
    LEXICAL_TOXICITY_TYPES,
    DEFAULT_LEVEL_THRESHOLDS,
)

@dataclass
class LexicalConfig:
    """
    Lexical detector (Stage 1) settings.

    Attributes:
        enabled: Enable lexical detection
        case_sensitive: Case-sensitive matching
        word_boundary: Require word boundaries for matches
        use_stemming: Apply stemming before matching
        custom_wordlist_path: Path to custom wordlist file
        severity_boost_exact: Confidence boost for exact matches
        max_matches_per_text: Limit matches per text (performance)
    """
    enabled: bool = True
    case_sensitive: bool = False
    word_boundary: bool = True
    use_stemming: bool = False
    custom_wordlist_path: Optional[str] = None
    severity_boost_exact: float = 0.1
    max_matches_per_text: int = 100


@dataclass
class DetoxifyConfig:
    """
    Detoxify model (Stage 2) settings.

    Output dimensions (unbiased model):
        - toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit

    Attributes:
        enabled: Enable Detoxify detection
        model_name: Model variant (original, unbiased, multilingual)
        device: Device to run on (cpu, cuda, mps)
        threshold_toxicity: Threshold for toxicity score (> threshold = toxic)
        threshold_severe_toxicity: Threshold for severe_toxicity
        threshold_obscene: Threshold for obscene content
        threshold_threat: Threshold for threats
        threshold_insult: Threshold for insults
        threshold_identity_attack: Threshold for identity-based attacks
        threshold_sexual_explicit: Threshold for sexual content
        batch_size: Batch size for inference
        max_length: Maximum sequence length (tokens)
    """
    enabled: bool = True
    model_name: str = "unbiased"  # original, unbiased, multilingual
    device: str = "cpu"
    threshold_toxicity: float = 0.7
    threshold_severe_toxicity: float = 0.5
    threshold_obscene: float = 0.7
    threshold_threat: float = 0.5
    threshold_insult: float = 0.7
    threshold_identity_attack: float = 0.5
    threshold_sexual_explicit: float = 0.7
    batch_size: int = 16
    max_length: int = 512


@dataclass
class HateBERTConfig:
    """
    HateBERT/transformer model (Stage 3) settings.

    Attributes:
        enabled: Enable HateBERT detection
        model_name: HuggingFace model name
        device: Device to run on (cpu, cuda, mps)
        batch_size: Batch size for inference
        max_length: Maximum sequence length (tokens)
        chunk_size: Chunk size for long documents
        chunk_overlap: Overlap between chunks
        confidence_threshold: Minimum confidence to report
    """
    enabled: bool = True
    model_name: str = "GroNLP/hateBERT"
    device: str = "cpu"
    batch_size: int = 8
    max_length: int = 512
    chunk_size: int = 512
    chunk_overlap: int = 50
    confidence_threshold: float = 0.6


@dataclass
class CascadeConfig:
    """
    Cascade detection settings for 3-stage pipeline.

    The cascade runs detectors in stages:
        Stage 1: Lexical (fast) - wordlists and patterns
        Stage 2: Detoxify (moderate) - multi-dimensional transformer scores
        Stage 3: HateBERT (thorough) - domain-adapted deep analysis

    Early-exit optimization skips expensive stages when earlier stages
    provide confident results.

    Attributes:
        enabled: Use cascade mode (vs parallel voting)
        skip_detoxify_if_clean: Skip Detoxify if lexical finds nothing
        skip_hatebert_if_detoxify_confident: Skip HateBERT if Detoxify is confident
        detoxify_confidence_threshold: Confidence above which Detoxify is trusted alone
        always_run_hatebert_for_types: Always run Stage 3 for these high-risk types
        text_length_threshold: Always run full pipeline above this length
    """
    enabled: bool = True
    skip_detoxify_if_clean: bool = True
    skip_hatebert_if_detoxify_confident: bool = True
    detoxify_confidence_threshold: float = 0.85
    always_run_hatebert_for_types: Set[ToxicityType] = field(
        default_factory=lambda: {ToxicityType.HATE_SPEECH, ToxicityType.IDENTITY_ATTACK}
    )
    text_length_threshold: int = 5000


@dataclass
class VotingConfig:
    """
    Voting ensemble configuration for combining detector outputs.

    Attributes:
        voting_strategy: How to combine votes (majority, unanimous, weighted)
        confidence_aggregation: How to combine confidence (average, max, weighted)
        detector_weights: Weights per detector for weighted voting
    """
    voting_strategy: str = "weighted"
    confidence_aggregation: str = "weighted"
    detector_weights: Dict[str, float] = field(default_factory=lambda: {
        "lexical": 0.2,
        "detoxify": 0.5,
        "hatebert": 0.3,
    })


@dataclass
class FilterConfig:
    """
    Content filtering settings.

    Attributes:
        enabled: Enable content filtering/redaction
        action_by_level: Action to take per severity level
        redact_format: Format for redacted content
        preserve_length: Keep redacted text same length
        use_substitution: Use mild word substitutions instead of redaction
    """
    enabled: bool = True
    action_by_level: Dict[ToxicityLevel, ToxicityAction] = field(default_factory=lambda: {
        ToxicityLevel.NONE: ToxicityAction.ALLOW,
        ToxicityLevel.LOW: ToxicityAction.FLAG,
        ToxicityLevel.MEDIUM: ToxicityAction.FLAG,
        ToxicityLevel.HIGH: ToxicityAction.REDACT,
        ToxicityLevel.SEVERE: ToxicityAction.BLOCK,
    })
    redact_format: str = "[REDACTED]"
    preserve_length: bool = False
    use_substitution: bool = False


@dataclass
class ToxicityDetectorConfig(BaseValidatorConfig):
    """
    Configuration for toxicity detectors.

    Attributes:
        name: Configuration name
        enabled_types: Set of ToxicityType to detect
        level_thresholds: Confidence thresholds per severity level
        max_spans_per_text: Safety limit per text
        languages: Supported languages for detection
        lexical: Lexical detector (Stage 1) settings
        detoxify: Detoxify model (Stage 2) settings
        hatebert: HateBERT model (Stage 3) settings
        cascade: Cascade detection settings
        voting: Voting ensemble settings
        filter: Content filtering settings
    """
    # Override base
    name: str = "toxicity_detector"

    # Toxicity-specific
    enabled_types: Set[ToxicityType] = field(default_factory=lambda: set(ToxicityType))
    level_thresholds: Dict[ToxicityLevel, float] = field(
        default_factory=lambda: DEFAULT_LEVEL_THRESHOLDS.copy()
    )
    max_spans_per_text: int = 100
    languages: Set[str] = field(default_factory=lambda: {"en"})

    # Nested configs
    lexical: LexicalConfig = field(default_factory=LexicalConfig)
    detoxify: DetoxifyConfig = field(default_factory=DetoxifyConfig)
    hatebert: HateBERTConfig = field(default_factory=HateBERTConfig)
    cascade: CascadeConfig = field(default_factory=CascadeConfig)
    voting: VotingConfig = field(default_factory=VotingConfig)
    filter: FilterConfig = field(default_factory=FilterConfig)

    def validate(self) -> List[str]:
        """Validate toxicity-specific configuration."""
        errors = super().validate()

        if self.max_spans_per_text < 1:
            errors.append("max_spans_per_text must be at least 1")

        if self.lexical.max_matches_per_text < 1:
            errors.append("lexical.max_matches_per_text must be at least 1")

        if self.detoxify.enabled and self.detoxify.model_name not in ("original", "unbiased", "multilingual"):
            errors.append("detoxify.model_name must be one of: original, unbiased, multilingual")

        if not 0 <= self.lexical.severity_boost_exact <= 1:
            errors.append("lexical.severity_boost_exact must be between 0 and 1")

        for level, threshold in self.level_thresholds.items():
            if not 0 <= threshold <= 1:
                errors.append(f"level_thresholds[{level.value}] must be between 0 and 1")

        return errors

    def get_level_for_confidence(self, confidence: float) -> ToxicityLevel:
        """Determine severity level based on confidence score."""
        if confidence >= self.level_thresholds.get(ToxicityLevel.SEVERE, 0.9):
            return ToxicityLevel.SEVERE
        elif confidence >= self.level_thresholds.get(ToxicityLevel.HIGH, 0.7):
            return ToxicityLevel.HIGH
        elif confidence >= self.level_thresholds.get(ToxicityLevel.MEDIUM, 0.5):
            return ToxicityLevel.MEDIUM
        elif confidence >= self.level_thresholds.get(ToxicityLevel.LOW, 0.3):
            return ToxicityLevel.LOW
        return ToxicityLevel.NONE

    # =========================================================================
    # PRESETS
    # =========================================================================

    @classmethod
    def lexical_only_preset(cls) -> 'ToxicityDetectorConfig':
        """
        Lexical-only configuration (Stage 1 only).

        Fast, CPU-only detection using wordlists.
        Good for pre-filtering large datasets.
        """
        return cls(
            name="lexical_only",
            enabled_types=LEXICAL_TOXICITY_TYPES,
            lexical=LexicalConfig(enabled=True),
            detoxify=DetoxifyConfig(enabled=False),
            hatebert=HateBERTConfig(enabled=False),
            cascade=CascadeConfig(enabled=False),
        )

    @classmethod
    def nuanced_preset(cls) -> 'ToxicityDetectorConfig':
        """
        Nuanced configuration combining lexical + detoxify.

        Combines fast lexical detection with multi-dimensional transformer
        scoring for more nuanced toxicity detection. Skips HateBERT for
        better performance while maintaining good precision.

        Best for:
            - Production environments needing balanced speed/accuracy
            - Content moderation with multi-dimensional insights
            - Detecting subtle forms of toxicity (insults, identity attacks)
        """
        return cls(
            name="nuanced",
            lexical=LexicalConfig(enabled=True),
            detoxify=DetoxifyConfig(enabled=True),
            hatebert=HateBERTConfig(enabled=False),
            cascade=CascadeConfig(
                enabled=True,
                skip_detoxify_if_clean=False,  # Always run detoxify for nuanced analysis
                skip_hatebert_if_detoxify_confident=True,  # No HateBERT needed
            ),
            voting=VotingConfig(
                voting_strategy="weighted",
                confidence_aggregation="weighted",
                detector_weights={
                    "lexical": 0.3,
                    "detoxify": 0.7,
                },
            ),
        )

    @classmethod
    def fast_preset(cls) -> 'ToxicityDetectorConfig':
        """
        Fast configuration for high-throughput.

        Aggressive early-exit, higher thresholds.
        Use for large-scale pre-filtering.
        """
        return cls(
            name="fast",
            min_confidence=0.7,
            cascade=CascadeConfig(
                enabled=True,
                skip_detoxify_if_clean=True,
                skip_hatebert_if_detoxify_confident=True,
                detoxify_confidence_threshold=0.7,
                text_length_threshold=2000,
            ),
        )

    @classmethod
    def hatebert_preset(cls) -> 'ToxicityDetectorConfig':
        """
        HateBERT-focused configuration for hate speech detection.

        """
        return cls(
            name="hatebert",
            enabled_types={ToxicityType.HATE_SPEECH, ToxicityType.IDENTITY_ATTACK, ToxicityType.THREAT},
            lexical=LexicalConfig(enabled=True),
            detoxify=DetoxifyConfig(
                enabled=True,
                threshold_identity_attack=0.4,  # Lower threshold to catch more
            ),
            hatebert=HateBERTConfig(
                enabled=True,
                model_name="GroNLP/hateBERT",
                confidence_threshold=0.5,
            ),
            cascade=CascadeConfig(
                enabled=True,
                skip_detoxify_if_clean=False,  # Always run detoxify
                skip_hatebert_if_detoxify_confident=False,  # Always run HateBERT for thorough analysis
                always_run_hatebert_for_types={ToxicityType.HATE_SPEECH, ToxicityType.IDENTITY_ATTACK},
            ),
            voting=VotingConfig(
                voting_strategy="weighted",
                confidence_aggregation="weighted",
                detector_weights={
                    "lexical": 0.15,
                    "detoxify": 0.35,
                    "hatebert": 0.50,  # HateBERT gets highest weight
                },
            ),
            filter=FilterConfig(
                enabled=True,
                action_by_level={
                    ToxicityLevel.NONE: ToxicityAction.ALLOW,
                    ToxicityLevel.LOW: ToxicityAction.FLAG,
                    ToxicityLevel.MEDIUM: ToxicityAction.FLAG,
                    ToxicityLevel.HIGH: ToxicityAction.REDACT,
                    ToxicityLevel.SEVERE: ToxicityAction.BLOCK,
                },
            ),
        )

    # =========================================================================
    # SERIALIZATION
    # =========================================================================

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ToxicityDetectorConfig':
        """Create config from dictionary (API request)."""
        data = data.copy()

        # Parse enabled_types
        if 'enabled_types' in data:
            data['enabled_types'] = {
                ToxicityType(t) if isinstance(t, str) else t
                for t in data['enabled_types']
            }

        # Parse level_thresholds
        if 'level_thresholds' in data:
            data['level_thresholds'] = {
                ToxicityLevel(k) if isinstance(k, str) else k: v
                for k, v in data['level_thresholds'].items()
            }

        # Parse nested configs
        if 'lexical' in data and isinstance(data['lexical'], dict):
            data['lexical'] = LexicalConfig(**data['lexical'])

        if 'detoxify' in data and isinstance(data['detoxify'], dict):
            data['detoxify'] = DetoxifyConfig(**data['detoxify'])

        if 'hatebert' in data and isinstance(data['hatebert'], dict):
            data['hatebert'] = HateBERTConfig(**data['hatebert'])

        if 'cascade' in data and isinstance(data['cascade'], dict):
            cascade_data = data['cascade']
            if 'always_run_hatebert_for_types' in cascade_data:
                cascade_data['always_run_hatebert_for_types'] = {
                    ToxicityType(t) if isinstance(t, str) else t
                    for t in cascade_data['always_run_hatebert_for_types']
                }
            data['cascade'] = CascadeConfig(**cascade_data)

        if 'voting' in data and isinstance(data['voting'], dict):
            data['voting'] = VotingConfig(**data['voting'])

        if 'filter' in data and isinstance(data['filter'], dict):
            filter_data = data['filter']
            if 'action_by_level' in filter_data:
                filter_data['action_by_level'] = {
                    ToxicityLevel(k) if isinstance(k, str) else k: ToxicityAction(v) if isinstance(v, str) else v
                    for k, v in filter_data['action_by_level'].items()
                }
            data['filter'] = FilterConfig(**filter_data)

        # Parse base configs
        if 'audit' in data and isinstance(data['audit'], dict):
            data['audit'] = BaseAuditConfig(**data['audit'])

        if 'performance' in data and isinstance(data['performance'], dict):
            data['performance'] = BasePerformanceConfig(**data['performance'])

        if 'languages' in data:
            data['languages'] = set(data['languages'])

        return cls(**data)
