"""Base class for toxicity detectors."""

from abc import abstractmethod
from typing import List, Dict, Any, Optional

from validation.base import BaseValidator
from validation.toxicity.config import ToxicityDetectorConfig
from validation.toxicity.models import ToxicSpan, ToxicityResult, ToxicityScores
from validation.toxicity.enums import ToxicityLevel, ToxicityAction


class BaseToxicityDetector(BaseValidator[ToxicSpan, ToxicityResult]):
    """
    Abstract base class for all toxicity detectors.

    Provides:
        - Common filtering/redaction methods
        - Statistics tracking
        - Batch processing
        - Confidence-to-level mapping

    Subclasses must implement:
        - detect(): Find toxic spans in text
        - _reset_stats(): Initialize statistics

    Subclasses:
        - LexicalToxicityDetector: Pattern/wordlist-based (Stage 1)
        - PerspectiveToxicityDetector: Perspective API (Stage 2) - future
        - HateBERTToxicityDetector: Transformer model (Stage 3) - future
        - CascadeToxicityDetector: 3-stage cascade - future
    """

    def __init__(self, config: ToxicityDetectorConfig = None):
        """
        Initialize detector.

        Args:
            config: Detector configuration (uses defaults if None)
        """
        self.config = config or ToxicityDetectorConfig()
        self._stats: Dict[str, Any] = {}
        self._reset_stats()

    @abstractmethod
    def detect(self, text: str) -> List[ToxicSpan]:
        """
        Detect toxic spans in text.

        Args:
            text: Input text to scan

        Returns:
            List of detected ToxicSpan objects
        """
        pass

    def process(self, text: str) -> ToxicityResult:
        """
        Full detection pipeline: detect + filter.

        Args:
            text: Input text to scan

        Returns:
            ToxicityResult with spans and filtered text
        """
        spans = self.detect(text)

        # Calculate aggregate scores and level
        confidence = self._aggregate_confidence(spans)
        level = self.config.get_level_for_confidence(confidence)
        scores = self._calculate_scores(spans)

        # Determine if toxic based on threshold
        is_toxic = confidence >= self.config.min_confidence

        # Filter/redact if enabled
        filtered_text = None
        if self.config.filter.enabled and spans:
            filtered_text = self.filter_text(text, spans)

        self._stats['texts_processed'] += 1

        return ToxicityResult(
            text=text if self.config.audit.include_original_text else "",
            is_toxic=is_toxic,
            toxicity_level=level,
            confidence=confidence,
            scores=scores,
            spans=spans,
            filtered_text=filtered_text,
            stats=self.get_stats(),
        )

    # =========================================================================
    # FILTERING
    # =========================================================================

    def filter_text(
        self,
        text: str,
        spans: List[ToxicSpan],
        action_override: Optional[ToxicityAction] = None
    ) -> str:
        """
        Filter/redact toxic content from text.

        Args:
            text: Original text
            spans: Detected toxic spans
            action_override: Override configured action

        Returns:
            Filtered text with toxic content handled
        """
        if not spans:
            return text

        # Sort by position (reverse) to replace from end
        sorted_spans = sorted(spans, key=lambda s: s.start, reverse=True)

        filtered = text

        for span in sorted_spans:
            action = action_override or self._get_action_for_span(span)

            if action == ToxicityAction.REDACT:
                replacement = self._redact_span(span)
                filtered = filtered[:span.start] + replacement + filtered[span.end:]
                self._stats['spans_redacted'] += 1
            elif action == ToxicityAction.BLOCK:
                # For block action at span level, we redact
                # Full block is handled at result level
                replacement = self._redact_span(span)
                filtered = filtered[:span.start] + replacement + filtered[span.end:]
                self._stats['spans_blocked'] += 1

        return filtered

    def _get_action_for_span(self, span: ToxicSpan) -> ToxicityAction:
        """Determine action based on span's severity level."""
        return self.config.filter.action_by_level.get(
            span.level,
            ToxicityAction.FLAG
        )

    def _redact_span(self, span: ToxicSpan) -> str:
        """Generate redaction replacement for a span."""
        # Use substitution if enabled
        if self.config.filter.use_substitution:
            from validation.toxicity.substitutions import substitute_toxic_span
            return substitute_toxic_span(span.toxicity_type, span.text)

        redact_format = self.config.filter.redact_format

        if self.config.filter.preserve_length:
            # Repeat redact char to match original length
            base_char = redact_format[0] if redact_format else '*'
            return base_char * len(span.text)

        return redact_format

    # =========================================================================
    # SCORING
    # =========================================================================

    def _aggregate_confidence(self, spans: List[ToxicSpan]) -> float:
        """
        Aggregate confidence scores from multiple spans.

        Uses max confidence by default.
        """
        if not spans:
            return 0.0
        return max(s.confidence for s in spans)

    def _calculate_scores(self, spans: List[ToxicSpan]) -> ToxicityScores:
        """
        Calculate multi-dimensional toxicity scores from spans.

        Maps span types to Perspective API dimensions.
        """
        from validation.toxicity.enums import ToxicityType

        scores = ToxicityScores()

        if not spans:
            return scores

        # Group spans by type and get max confidence for each
        type_scores: Dict[ToxicityType, float] = {}
        for span in spans:
            current = type_scores.get(span.toxicity_type, 0.0)
            type_scores[span.toxicity_type] = max(current, span.confidence)

        # Map to Perspective dimensions
        if ToxicityType.TOXICITY in type_scores:
            scores.toxicity = type_scores[ToxicityType.TOXICITY]
        if ToxicityType.SEVERE_TOXICITY in type_scores:
            scores.severe_toxicity = type_scores[ToxicityType.SEVERE_TOXICITY]
        if ToxicityType.IDENTITY_ATTACK in type_scores:
            scores.identity_attack = type_scores[ToxicityType.IDENTITY_ATTACK]
        if ToxicityType.INSULT in type_scores:
            scores.insult = type_scores[ToxicityType.INSULT]
        if ToxicityType.PROFANITY in type_scores:
            scores.profanity = type_scores[ToxicityType.PROFANITY]
        if ToxicityType.THREAT in type_scores:
            scores.threat = type_scores[ToxicityType.THREAT]

        # If no direct mapping, use max as general toxicity
        if scores.toxicity == 0.0 and type_scores:
            scores.toxicity = max(type_scores.values())

        return scores

    # =========================================================================
    # CONTEXT EXTRACTION
    # =========================================================================

    def _extract_context(self, text: str, start: int, end: int) -> str:
        """
        Extract surrounding context for a match.

        Args:
            text: Full text
            start: Match start position
            end: Match end position

        Returns:
            Context string with ellipsis markers
        """
        ctx_chars = self.config.audit.context_chars

        ctx_start = max(0, start - ctx_chars)
        ctx_end = min(len(text), end + ctx_chars)

        prefix = "..." if ctx_start > 0 else ""
        suffix = "..." if ctx_end < len(text) else ""

        context = text[ctx_start:start] + "[MATCH]" + text[end:ctx_end]
        return f"{prefix}{context}{suffix}"

    # =========================================================================
    # STATISTICS
    # =========================================================================

    def _reset_stats(self) -> None:
        """Reset statistics counters."""
        self._stats = {
            'texts_processed': 0,
            'spans_detected': 0,
            'spans_redacted': 0,
            'spans_blocked': 0,
            'by_type': {},
            'by_level': {},
        }

    def _update_type_stats(self, toxicity_type) -> None:
        """Update per-type statistics."""
        type_key = toxicity_type.value
        if type_key not in self._stats['by_type']:
            self._stats['by_type'][type_key] = 0
        self._stats['by_type'][type_key] += 1

    def _update_level_stats(self, level: ToxicityLevel) -> None:
        """Update per-level statistics."""
        level_key = level.value
        if level_key not in self._stats['by_level']:
            self._stats['by_level'][level_key] = 0
        self._stats['by_level'][level_key] += 1

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return self._stats.copy()
