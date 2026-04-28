"""Toxicity-specific enums and mappings."""

from enum import Enum
from typing import Set


class ToxicityType(Enum):
    """
    Types of toxic content detected.

    Based on Detoxify model dimensions + additional categories.

    Detoxify (unbiased model) outputs:
        - toxicity, severe_toxicity, obscene, threat, insult, identity_attack, sexual_explicit
    """
    # Core Detoxify dimensions (unbiased model)
    TOXICITY = "TOXICITY"                   # General toxicity
    SEVERE_TOXICITY = "SEVERE_TOXICITY"     # Highly toxic content
    IDENTITY_ATTACK = "IDENTITY_ATTACK"     # Attacks based on identity
    INSULT = "INSULT"                       # Insulting language
    PROFANITY = "PROFANITY"                 # Profane/vulgar language (mapped from obscene)
    THREAT = "THREAT"                       # Threatening language
    OBSCENE = "OBSCENE"                     # Obscene content (Detoxify dimension)
    SEXUAL_EXPLICIT = "SEXUAL_EXPLICIT"     # Sexually explicit (Detoxify dimension)

    # Extended categories
    HATE_SPEECH = "HATE_SPEECH"             # Hateful content toward groups
    HARASSMENT = "HARASSMENT"               # Targeted harassment
    SEXUAL_CONTENT = "SEXUAL_CONTENT"       # Explicit sexual content (general)
    VIOLENCE = "VIOLENCE"                   # Violent content/glorification
    SELF_HARM = "SELF_HARM"                 # Self-harm related content
    DANGEROUS = "DANGEROUS"                 # Dangerous/illegal activities


class ToxicityLevel(Enum):
    """Severity levels for toxic content."""
    NONE = "none"           # No toxicity detected
    LOW = "low"             # Mild toxicity (borderline)
    MEDIUM = "medium"       # Moderate toxicity
    HIGH = "high"           # High toxicity
    SEVERE = "severe"       # Severe/extreme toxicity


class ToxicityAction(Enum):
    """Actions to take on toxic content."""
    ALLOW = "allow"         # Allow content through
    FLAG = "flag"           # Flag for review
    REDACT = "redact"       # Redact toxic portions
    BLOCK = "block"         # Block entirely


# =============================================================================
# TYPE SETS (for filtering by detection method)
# =============================================================================

LEXICAL_TOXICITY_TYPES: Set[ToxicityType] = {
    ToxicityType.PROFANITY,
    ToxicityType.INSULT,
    ToxicityType.HATE_SPEECH,
    ToxicityType.THREAT,
    ToxicityType.SEXUAL_CONTENT,
}
"""Toxicity types detected by lexical/pattern matching (Stage 1)."""

DETOXIFY_TOXICITY_TYPES: Set[ToxicityType] = {
    ToxicityType.TOXICITY,
    ToxicityType.SEVERE_TOXICITY,
    ToxicityType.IDENTITY_ATTACK,
    ToxicityType.INSULT,
    ToxicityType.OBSCENE,
    ToxicityType.THREAT,
    ToxicityType.SEXUAL_EXPLICIT,
}
"""Toxicity types detected by Detoxify model (Stage 2)."""

MODEL_TOXICITY_TYPES: Set[ToxicityType] = {
    ToxicityType.TOXICITY,
    ToxicityType.HATE_SPEECH,
    ToxicityType.HARASSMENT,
    ToxicityType.VIOLENCE,
    ToxicityType.SELF_HARM,
    ToxicityType.DANGEROUS,
}
"""Toxicity types detected by HateBERT/transformer models (Stage 3)."""


# =============================================================================
# SEVERITY THRESHOLDS
# =============================================================================

DEFAULT_LEVEL_THRESHOLDS = {
    ToxicityLevel.LOW: 0.3,
    ToxicityLevel.MEDIUM: 0.5,
    ToxicityLevel.HIGH: 0.7,
    ToxicityLevel.SEVERE: 0.9,
}
"""Default confidence thresholds for each severity level."""


# =============================================================================
# CASCADE STAGE MAPPINGS
# =============================================================================

CASCADE_STAGES = {
    1: "lexical",       # Fast pattern matching
    2: "detoxify",      # Detoxify transformer model
    3: "hatebert",      # HateBERT + context
}
"""Mapping of cascade stages to detector names."""


# =============================================================================
# DETOXIFY OUTPUT MAPPING
# =============================================================================

DETOXIFY_OUTPUT_TO_TYPE = {
    "toxicity": ToxicityType.TOXICITY,
    "severe_toxicity": ToxicityType.SEVERE_TOXICITY,
    "obscene": ToxicityType.OBSCENE,
    "threat": ToxicityType.THREAT,
    "insult": ToxicityType.INSULT,
    "identity_attack": ToxicityType.IDENTITY_ATTACK,
    "sexual_explicit": ToxicityType.SEXUAL_EXPLICIT,
}
"""Mapping from Detoxify output keys to ToxicityType enum."""


# =============================================================================
# HATEBERT OUTPUT MAPPING
# =============================================================================

HATEBERT_OUTPUT_TO_TYPE = {
    "hate": ToxicityType.HATE_SPEECH,
    "not_hate": None,  # No toxicity type for non-hateful
}
"""Mapping from HateBERT output labels to ToxicityType enum."""

HATEBERT_LABEL_MAP = {
    0: "not_hate",
    1: "hate",
}
"""Mapping from HateBERT label indices to label names."""
