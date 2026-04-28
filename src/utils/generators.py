"""Shared synthetic data generation utilities.

Provides common infrastructure for generating synthetic replacement data
across different validation domains (PII, toxicity, etc.).

Supports both simple random generation and context-aware smart generation
using masked language models (BERT).
"""

import logging
import random
import string
from typing import Callable, Dict, List, Optional, TypeVar, Generic, Set, Any
from enum import Enum

logger = logging.getLogger(__name__)


# =============================================================================
# RANDOM UTILITIES
# =============================================================================

def random_string(length: int, chars: str = string.ascii_lowercase) -> str:
    """Generate a random string of specified length."""
    return ''.join(random.choices(chars, k=length))


def random_digits(length: int) -> str:
    """Generate a random digit string of specified length."""
    return ''.join(random.choices(string.digits, k=length))


def random_hex(length: int, uppercase: bool = True) -> str:
    """Generate a random hex string of specified length."""
    chars = string.hexdigits[:16].upper() if uppercase else string.hexdigits[:16].lower()
    return ''.join(random.choices(chars, k=length))


def random_choice(options: List[str]) -> str:
    """Pick a random item from a list."""
    return random.choice(options)


def random_int(min_val: int, max_val: int) -> int:
    """Generate a random integer in range [min_val, max_val]."""
    return random.randint(min_val, max_val)


# =============================================================================
# GENERATOR REGISTRY
# =============================================================================

T = TypeVar('T', bound=Enum)


class SmartGenerator:
    """Context-aware generator using Masked Language Models.

    Uses BERT-style models to predict contextually appropriate replacements
    that fit grammatically and semantically in the surrounding text.

    Example:
        >>> smart = SmartGenerator()
        >>> smart.generate("Contact me at john@company.com for details", 14, 30)
        'someone@example.com'  # contextually appropriate replacement
    """

    def __init__(
        self,
        model_name: str = "bert-base-uncased",
        device: str = "cpu",
        top_k: int = 50,
        blocklist: Optional[Set[str]] = None,
    ):
        self.model_name = model_name
        self.device = device
        self.top_k = top_k
        self.blocklist = blocklist or set()
        self._model = None
        self._tokenizer = None
        self._initialized = False

    def _ensure_initialized(self) -> bool:
        """Lazy initialization of model and tokenizer."""
        if self._initialized:
            return True

        try:
            from transformers import AutoTokenizer, AutoModelForMaskedLM
            import torch

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self._model = AutoModelForMaskedLM.from_pretrained(self.model_name)
            self._model.to(self.device)
            self._model.eval()
            self._initialized = True
            logger.info(f"Loaded MLM model: {self.model_name}")
            return True
        except ImportError:
            logger.warning("transformers/torch not installed. Smart generation unavailable.")
            return False
        except Exception as e:
            logger.error(f"Failed to load MLM model: {e}")
            return False

    def generate(
        self,
        text: str,
        start: int,
        end: int,
        fallback: Optional[Callable[[], str]] = None,
    ) -> str:
        """Generate a contextually appropriate replacement.

        Args:
            text: Full text containing the span to replace.
            start: Start position of span.
            end: End position of span.
            fallback: Fallback generator if MLM fails.

        Returns:
            Contextually appropriate replacement string.
        """
        if not self._ensure_initialized():
            return fallback() if fallback else text[start:end]

        try:
            return self._predict_replacement(text, start, end, fallback)
        except Exception as e:
            logger.warning(f"MLM prediction failed: {e}")
            return fallback() if fallback else text[start:end]

    def _predict_replacement(
        self,
        text: str,
        start: int,
        end: int,
        fallback: Optional[Callable[[], str]] = None,
    ) -> str:
        """Use MLM to predict replacement."""
        import torch

        original_word = text[start:end].lower()

        # Build masked text
        masked_text = text[:start] + self._tokenizer.mask_token + text[end:]

        # Tokenize
        inputs = self._tokenizer(masked_text, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Find mask token position
        mask_token_id = self._tokenizer.mask_token_id
        mask_positions = (inputs["input_ids"] == mask_token_id).nonzero(as_tuple=True)[1]

        if len(mask_positions) == 0:
            return fallback() if fallback else original_word

        mask_pos = mask_positions[0].item()

        # Get predictions
        with torch.no_grad():
            outputs = self._model(**inputs)
            predictions = outputs.logits[0, mask_pos]

        # Get top-k predictions
        top_k_tokens = torch.topk(predictions, self.top_k)
        top_k_ids = top_k_tokens.indices.tolist()

        # Decode and filter predictions
        for token_id in top_k_ids:
            word = self._tokenizer.decode([token_id]).strip().lower()

            # Skip if same as original
            if word == original_word:
                continue

            # Skip if in blocklist
            if word in self.blocklist:
                continue

            # Skip very short or punctuation-only
            if len(word) < 2 or not any(c.isalnum() for c in word):
                continue

            return word

        return fallback() if fallback else original_word

    def add_to_blocklist(self, words: List[str]) -> None:
        """Add words to the blocklist."""
        self.blocklist.update(w.lower() for w in words)


# Global smart generator instance (lazy loaded)
_smart_generator: Optional[SmartGenerator] = None


def get_smart_generator(
    model_name: str = "bert-base-uncased",
    device: str = "cpu",
) -> SmartGenerator:
    """Get or create a shared SmartGenerator instance."""
    global _smart_generator
    if _smart_generator is None:
        _smart_generator = SmartGenerator(model_name=model_name, device=device)
    return _smart_generator


class GeneratorRegistry(Generic[T]):
    """Registry for synthetic data generators.

    Type-safe registry that maps enum types to generator functions.
    Supports both simple generation and context-aware smart generation.

    Example:
        >>> registry = GeneratorRegistry[PIIType]()
        >>> @registry.register(PIIType.EMAIL)
        ... def gen_email():
        ...     return "user@example.com"
        >>> registry.generate(PIIType.EMAIL)
        'user@example.com'
        >>> # Smart generation with context
        >>> registry.generate_smart(
        ...     PIIType.EMAIL,
        ...     "Contact john@acme.com for help",
        ...     start=8, end=21
        ... )
        'someone'  # contextually appropriate word
    """

    def __init__(
        self,
        fallback: Optional[Callable[[str], str]] = None,
        smart_generator: Optional[SmartGenerator] = None,
    ):
        self._generators: Dict[T, Callable[[], str]] = {}
        self._fallback = fallback or self._default_fallback
        self._smart_generator = smart_generator

    def _default_fallback(self, original: str) -> str:
        """Default fallback: random string matching original length."""
        return random_string(len(original), string.ascii_lowercase + string.digits)

    def _get_smart_generator(self) -> SmartGenerator:
        """Get or create smart generator."""
        if self._smart_generator is None:
            self._smart_generator = get_smart_generator()
        return self._smart_generator

    def register(self, key: T) -> Callable[[Callable[[], str]], Callable[[], str]]:
        """Decorator to register a generator function."""
        def decorator(func: Callable[[], str]) -> Callable[[], str]:
            self._generators[key] = func
            return func
        return decorator

    def set(self, key: T, generator: Callable[[], str]) -> None:
        """Directly register a generator function."""
        self._generators[key] = generator

    def generate(self, key: T, original: Optional[str] = None) -> str:
        """Generate synthetic data for the given type (simple mode)."""
        generator = self._generators.get(key)
        if generator:
            return generator()
        return self._fallback(original or "")

    def generate_smart(
        self,
        key: T,
        text: str,
        start: int,
        end: int,
    ) -> str:
        """Generate context-aware replacement using MLM.

        Falls back to simple generation if MLM unavailable.

        Args:
            key: The type enum for fallback generation.
            text: Full text containing the span to replace.
            start: Start position of span.
            end: End position of span.

        Returns:
            Contextually appropriate replacement string.
        """
        smart_gen = self._get_smart_generator()
        fallback = self._generators.get(key) or (lambda: self._fallback(text[start:end]))
        return smart_gen.generate(text, start, end, fallback)

    def has(self, key: T) -> bool:
        """Check if a generator is registered for the given type."""
        return key in self._generators

    def keys(self) -> List[T]:
        """Return list of registered types."""
        return list(self._generators.keys())


# =============================================================================
# COMMON SAFE REPLACEMENTS
# =============================================================================

SAFE_EMAIL_DOMAINS = ["example.com", "example.org", "example.net"]
SAFE_PHONE_PREFIX = "555"  # Reserved for fictional use in US
SAFE_IPV4_PREFIX = "192.0.2"  # TEST-NET-1 (RFC 5737)
SAFE_IPV6_PREFIX = "2001:db8"  # Documentation prefix (RFC 3849)


def generate_safe_email() -> str:
    """Generate a safe synthetic email address."""
    return f"user{random_digits(4)}@{random_choice(SAFE_EMAIL_DOMAINS)}"


def generate_safe_phone_us() -> str:
    """Generate a safe US phone number (555 prefix)."""
    return f"{SAFE_PHONE_PREFIX}-{random_digits(3)}-{random_digits(4)}"


def generate_safe_ipv4() -> str:
    """Generate a safe IPv4 address (TEST-NET-1 range)."""
    return f"{SAFE_IPV4_PREFIX}.{random_int(1, 254)}"


def generate_safe_ipv6() -> str:
    """Generate a safe IPv6 address (documentation prefix)."""
    segments = [random_hex(4, uppercase=False) for _ in range(6)]
    return f"{SAFE_IPV6_PREFIX}:{':'.join(segments)}"
