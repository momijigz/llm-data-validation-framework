"""Detoxify toxicity detector (Stage 2): multi-dimensional toxicity scoring via the Detoxify transformer."""

from typing import List, Dict, Any, Optional
import logging

from .base import BaseToxicityDetector
from validation.toxicity.config import ToxicityDetectorConfig
from validation.toxicity.models import ToxicSpan, ToxicityResult, ToxicityScores
from validation.toxicity.enums import (
    ToxicityType,
    ToxicityLevel,
    DETOXIFY_OUTPUT_TO_TYPE,
)

logger = logging.getLogger(__name__)


class DetoxifyToxicityDetector(BaseToxicityDetector):
    """Stage 2: Detoxify transformer-based toxicity detection."""

    def __init__(self, config: ToxicityDetectorConfig = None):
        super().__init__(config)

        self._model = None
        self._model_loaded = False

        # Only load model if enabled
        if self.config.detoxify.enabled:
            self._load_model()

    def _load_model(self) -> None:
        """Load the Detoxify model."""
        try:
            from detoxify import Detoxify

            model_name = self.config.detoxify.model_name
            device = self.config.detoxify.device

            logger.info(f"Loading Detoxify model: {model_name} on {device}")

            self._model = Detoxify(model_name, device=device)
            self._model_loaded = True

            logger.info("Detoxify model loaded successfully")

        except ImportError:
            logger.error(
                "Detoxify library not installed. "
                "Install with: pip install detoxify torch"
            )
            self._model_loaded = False

        except Exception as e:
            logger.error(f"Failed to load Detoxify model: {e}")
            self._model_loaded = False

    def detect(self, text: str) -> List[ToxicSpan]:
        """Detect toxic content using Detoxify model."""
        if not text or not text.strip():
            return []

        if not self._model_loaded:
            logger.warning("Detoxify model not loaded, skipping detection")
            return []

        spans: List[ToxicSpan] = []

        # Get predictions from model
        scores = self._get_scores(text)

        # Check each dimension against its threshold
        for dim_name, toxicity_type in DETOXIFY_OUTPUT_TO_TYPE.items():
            score = scores.get(dim_name, 0.0)
            threshold = self._get_threshold(dim_name)

            if score >= threshold:
                level = self.config.get_level_for_confidence(score)

                span = ToxicSpan(
                    text=text,  # Detoxify scores whole text, not spans
                    toxicity_type=toxicity_type,
                    start=0,
                    end=len(text),
                    confidence=score,
                    level=level,
                    detector="detoxify",
                    context="",  # Full text analysis, no specific context
                    matched_pattern=dim_name,
                )
                spans.append(span)

                self._stats['spans_detected'] += 1
                self._update_type_stats(toxicity_type)
                self._update_level_stats(level)

        return spans

    def _get_scores(self, text: str) -> Dict[str, float]:
        """Get toxicity scores from the model as dimension -> score."""
        try:
            results = self._model.predict(text)

            # Results is a dict like:
            # {'toxicity': 0.98, 'severe_toxicity': 0.87, ...}
            return {k: float(v) for k, v in results.items()}

        except Exception as e:
            logger.error(f"Detoxify prediction failed: {e}")
            return {}

    def _get_threshold(self, dimension: str) -> float:
        """Get threshold for a specific dimension."""
        threshold_map = {
            "toxicity": self.config.detoxify.threshold_toxicity,
            "severe_toxicity": self.config.detoxify.threshold_severe_toxicity,
            "obscene": self.config.detoxify.threshold_obscene,
            "threat": self.config.detoxify.threshold_threat,
            "insult": self.config.detoxify.threshold_insult,
            "identity_attack": self.config.detoxify.threshold_identity_attack,
            "sexual_explicit": self.config.detoxify.threshold_sexual_explicit,
        }
        return threshold_map.get(dimension, self.config.min_confidence)

    def process(self, text: str) -> ToxicityResult:
        """Full detection pipeline with multi-dimensional scoring."""
        if not text or not text.strip():
            return ToxicityResult(text="", is_toxic=False)

        if not self._model_loaded:
            logger.warning("Detoxify model not loaded, returning empty result")
            return ToxicityResult(
                text=text if self.config.audit.include_original_text else "",
                is_toxic=False,
            )

        # Get raw scores
        raw_scores = self._get_scores(text)

        # Build ToxicityScores object
        scores = ToxicityScores(
            toxicity=raw_scores.get("toxicity", 0.0),
            severe_toxicity=raw_scores.get("severe_toxicity", 0.0),
            identity_attack=raw_scores.get("identity_attack", 0.0),
            insult=raw_scores.get("insult", 0.0),
            profanity=raw_scores.get("obscene", 0.0),  # Map obscene to profanity
            threat=raw_scores.get("threat", 0.0),
        )

        # Detect spans (dimensions above threshold)
        spans = self.detect(text)

        # Aggregate confidence (max of all scores)
        confidence = scores.max_score()
        level = self.config.get_level_for_confidence(confidence)
        is_toxic = confidence >= self.config.min_confidence

        # Filter text if enabled
        filtered_text = None
        if self.config.filter.enabled and is_toxic:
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
            cascade_stages_run=[2],  # Stage 2
        )

    def process_batch(self, texts: List[str]) -> List[ToxicityResult]:
        """Process multiple texts in batch for efficiency."""
        if not self._model_loaded:
            return [
                ToxicityResult(text="", is_toxic=False)
                for _ in texts
            ]

        results = []
        batch_size = self.config.detoxify.batch_size

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = self._process_batch_internal(batch)
            results.extend(batch_results)

        return results

    def _process_batch_internal(self, texts: List[str]) -> List[ToxicityResult]:
        """Process a single batch of texts."""
        try:
            # Detoxify can handle list input
            batch_predictions = self._model.predict(texts)

            results = []
            for idx, text in enumerate(texts):
                # Extract scores for this text
                raw_scores = {
                    k: float(v[idx]) if hasattr(v, '__getitem__') else float(v)
                    for k, v in batch_predictions.items()
                }

                # Build result
                scores = ToxicityScores(
                    toxicity=raw_scores.get("toxicity", 0.0),
                    severe_toxicity=raw_scores.get("severe_toxicity", 0.0),
                    identity_attack=raw_scores.get("identity_attack", 0.0),
                    insult=raw_scores.get("insult", 0.0),
                    profanity=raw_scores.get("obscene", 0.0),
                    threat=raw_scores.get("threat", 0.0),
                )

                confidence = scores.max_score()
                level = self.config.get_level_for_confidence(confidence)
                is_toxic = confidence >= self.config.min_confidence

                # Build spans for dimensions above threshold
                spans = []
                for dim_name, toxicity_type in DETOXIFY_OUTPUT_TO_TYPE.items():
                    score = raw_scores.get(dim_name, 0.0)
                    threshold = self._get_threshold(dim_name)

                    if score >= threshold:
                        span_level = self.config.get_level_for_confidence(score)
                        spans.append(ToxicSpan(
                            text=text,
                            toxicity_type=toxicity_type,
                            start=0,
                            end=len(text),
                            confidence=score,
                            level=span_level,
                            detector="detoxify",
                            matched_pattern=dim_name,
                        ))

                self._stats['texts_processed'] += 1
                self._stats['spans_detected'] += len(spans)

                results.append(ToxicityResult(
                    text=text if self.config.audit.include_original_text else "",
                    is_toxic=is_toxic,
                    toxicity_level=level,
                    confidence=confidence,
                    scores=scores,
                    spans=spans,
                    cascade_stages_run=[2],
                ))

            return results

        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            return [
                ToxicityResult(text="", is_toxic=False)
                for _ in texts
            ]

    def get_raw_scores(self, text: str) -> Dict[str, float]:
        """Get raw toxicity scores without threshold filtering."""
        if not self._model_loaded:
            return {}
        return self._get_scores(text)

    def is_toxic(self, text: str) -> bool:
        """Quick check if any dimension exceeds its threshold."""
        scores = self._get_scores(text)
        if not scores:
            return False

        for dim_name, score in scores.items():
            threshold = self._get_threshold(dim_name)
            if score >= threshold:
                return True

        return False

    def get_max_toxicity(self, text: str) -> float:
        """Get maximum toxicity score across all dimensions."""
        scores = self._get_scores(text)
        if not scores:
            return 0.0
        return max(scores.values())

    def _reset_stats(self) -> None:
        """Reset statistics counters."""
        self._stats = {
            'texts_processed': 0,
            'spans_detected': 0,
            'spans_redacted': 0,
            'spans_blocked': 0,
            'by_type': {},
            'by_level': {},
            'model_name': self.config.detoxify.model_name,
            'device': self.config.detoxify.device,
        }

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded and ready."""
        return self._model_loaded
