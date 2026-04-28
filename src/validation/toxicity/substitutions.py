"""Synthetic substitution generators for toxic content.

Provides mild alternative text to replace toxic content while
preserving readability and context.
"""

from typing import Dict, List

from utils.generators import GeneratorRegistry, random_choice

from .enums import ToxicityType


toxicity_generators: GeneratorRegistry[ToxicityType] = GeneratorRegistry()
"""Registry for toxicity substitution generators."""


# =============================================================================
# MILD ALTERNATIVES WORDLISTS
# =============================================================================

PROFANITY_ALTERNATIVES = [
    "darn", "dang", "heck", "fudge", "shoot", "crud", "rats", "bother",
]

INSULT_ALTERNATIVES = [
    "silly person", "goofball", "knucklehead", "nincompoop", "doofus",
]

THREAT_ALTERNATIVES = [
    "[threat removed]", "[removed]",
]

HATE_SPEECH_ALTERNATIVES = [
    "[removed]", "[content removed]",
]

OBSCENE_ALTERNATIVES = [
    "[removed]", "****",
]

GENERIC_ALTERNATIVES = [
    "[removed]", "[content removed]", "****",
]


# =============================================================================
# GENERATOR REGISTRATIONS
# =============================================================================

@toxicity_generators.register(ToxicityType.PROFANITY)
def _gen_profanity() -> str:
    return random_choice(PROFANITY_ALTERNATIVES)


@toxicity_generators.register(ToxicityType.INSULT)
def _gen_insult() -> str:
    return random_choice(INSULT_ALTERNATIVES)


@toxicity_generators.register(ToxicityType.THREAT)
def _gen_threat() -> str:
    return random_choice(THREAT_ALTERNATIVES)


@toxicity_generators.register(ToxicityType.HATE_SPEECH)
def _gen_hate_speech() -> str:
    return random_choice(HATE_SPEECH_ALTERNATIVES)


@toxicity_generators.register(ToxicityType.OBSCENE)
def _gen_obscene() -> str:
    return random_choice(OBSCENE_ALTERNATIVES)


@toxicity_generators.register(ToxicityType.TOXICITY)
def _gen_toxicity() -> str:
    return random_choice(GENERIC_ALTERNATIVES)


@toxicity_generators.register(ToxicityType.SEVERE_TOXICITY)
def _gen_severe_toxicity() -> str:
    return "[removed]"


@toxicity_generators.register(ToxicityType.IDENTITY_ATTACK)
def _gen_identity_attack() -> str:
    return "[removed]"


@toxicity_generators.register(ToxicityType.SEXUAL_EXPLICIT)
def _gen_sexual_explicit() -> str:
    return "[removed]"


@toxicity_generators.register(ToxicityType.SEXUAL_CONTENT)
def _gen_sexual_content() -> str:
    return "[removed]"


@toxicity_generators.register(ToxicityType.VIOLENCE)
def _gen_violence() -> str:
    return "[removed]"


@toxicity_generators.register(ToxicityType.HARASSMENT)
def _gen_harassment() -> str:
    return "[removed]"


def substitute_toxic_span(toxicity_type: ToxicityType, original_text: str) -> str:
    """Generate a substitution for toxic content.

    Args:
        toxicity_type: The type of toxicity detected.
        original_text: The original toxic text (used for fallback).

    Returns:
        Mild alternative or placeholder text.
    """
    return toxicity_generators.generate(toxicity_type, original_text)
