"""Toxicity detection: 3-stage cascade (lexical -> Detoxify -> HateBERT)."""

from .enums import (
    ToxicityType,
    ToxicityLevel,
    ToxicityAction,
    LEXICAL_TOXICITY_TYPES,
    DETOXIFY_TOXICITY_TYPES,
    MODEL_TOXICITY_TYPES,
    DEFAULT_LEVEL_THRESHOLDS,
    CASCADE_STAGES,
    DETOXIFY_OUTPUT_TO_TYPE,
)
from .models import ToxicSpan, ToxicityScores, ToxicityResult
from .config import (
    ToxicityDetectorConfig,
    LexicalConfig,
    DetoxifyConfig,
    HateBERTConfig,
    CascadeConfig,
    VotingConfig,
    FilterConfig,
)
from .detectors import BaseToxicityDetector, LexicalToxicityDetector, DetoxifyToxicityDetector
from .substitutions import toxicity_generators, substitute_toxic_span

__all__ = [
    # Enums
    "ToxicityType",
    "ToxicityLevel",
    "ToxicityAction",
    "LEXICAL_TOXICITY_TYPES",
    "DETOXIFY_TOXICITY_TYPES",
    "MODEL_TOXICITY_TYPES",
    "DEFAULT_LEVEL_THRESHOLDS",
    "CASCADE_STAGES",
    "DETOXIFY_OUTPUT_TO_TYPE",
    # Models
    "ToxicSpan",
    "ToxicityScores",
    "ToxicityResult",
    # Config
    "ToxicityDetectorConfig",
    "LexicalConfig",
    "DetoxifyConfig",
    "HateBERTConfig",
    "CascadeConfig",
    "VotingConfig",
    "FilterConfig",
    # Detectors
    "BaseToxicityDetector",
    "LexicalToxicityDetector",
    "DetoxifyToxicityDetector",
    # Substitutions
    "toxicity_generators",
    "substitute_toxic_span",
]
