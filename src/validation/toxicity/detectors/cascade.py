"""
Cascade Toxicity Detector.

Orchestrates the 3-stage detection pipeline with early-exit optimization:
    Stage 1 - Lexical (fast): Profanity wordlists, slur dictionaries, patterns
    Stage 2 - Detoxify (moderate): Multi-dimensional transformer scores
    Stage 3 - HateBERT (thorough): Domain-adapted deep model analysis

Features:
    - Early-exit optimization to skip expensive stages
    - Configurable per-stage enabling
    - High-risk type detection forces full pipeline
    - Long text threshold for mandatory deep analysis
    - Result aggregation from multiple stages
"""

from typing import List, Dict, Any, Optional, Set
import logging

from .base import BaseToxicityDetector
from .lexical import LexicalToxicityDetector
from .detoxify import DetoxifyToxicityDetector
from .hatebert import HateBERTToxicityDetector
from validation.toxicity.config import ToxicityDetectorConfig
from validation.toxicity.models import ToxicSpan, ToxicityResult, ToxicityScores
from validation.toxicity.enums import ToxicityType, ToxicityLevel

logger = logging.getLogger(__name__)


class CascadeToxicityDetector(BaseToxicityDetector):
    """
    3-stage cascade toxicity detector with early-exit optimization.

    The cascade progressively applies more expensive detection methods,
    using early-exit to skip unnecessary stages:

    Stage 1 (Lexical):
        - Fast pattern/wordlist matching
        - If clean and skip_detoxify_if_clean=True, exit early

    Stage 2 (Detoxify):
        - Multi-dimensional transformer scoring
        - If confident and skip_hatebert_if_detoxify_confident=True, exit early

    Stage 3 (HateBERT):
        - Domain-adapted deep analysis
        - Always runs for high-risk types (HATE_SPEECH, IDENTITY_ATTACK)
        - Always runs for long texts above threshold

    Results from all executed stages are aggregated.
    """

    def __init__(self, config: ToxicityDetectorConfig = None):
        """
        Initialize cascade detector with all three stages.

        Args:
            config: Detector configuration
        """
        super().__init__(config)

        # Initialize stage detectors
        self._lexical: Optional[LexicalToxicityDetector] = None
        self._detoxify: Optional[DetoxifyToxicityDetector] = None
        self._hatebert: Optional[HateBERTToxicityDetector] = None

        self._load_detectors()

    def _load_detectors(self) -> None:
        """Load enabled stage detectors."""
        # Stage 1: Lexical
        if self.config.lexical.enabled:
            try:
                self._lexical = LexicalToxicityDetector(self.config)
                logger.info("Stage 1 (Lexical) detector loaded")
            except Exception as e:
                logger.error(f"Failed to load Lexical detector: {e}")

        # Stage 2: Detoxify
        if self.config.detoxify.enabled:
            try:
                self._detoxify = DetoxifyToxicityDetector(self.config)
                logger.info("Stage 2 (Detoxify) detector loaded")
            except Exception as e:
                logger.error(f"Failed to load Detoxify detector: {e}")

        # Stage 3: HateBERT
        if self.config.hatebert.enabled:
            try:
                self._hatebert = HateBERTToxicityDetector(self.config)
                logger.info("Stage 3 (HateBERT) detector loaded")
            except Exception as e:
                logger.error(f"Failed to load HateBERT detector: {e}")

    def detect(self, text: str) -> List[ToxicSpan]:
        """
        Detect toxic spans using cascade pipeline.

        Args:
            text: Input text to analyze

        Returns:
            List of ToxicSpan objects from all executed stages
        """
        if not text or not text.strip():
            return []

        all_spans: List[ToxicSpan] = []
        stages_run: List[int] = []

        # Stage 1: Lexical
        stage1_spans = self._run_stage1(text)
        if stage1_spans is not None:
            all_spans.extend(stage1_spans)
            stages_run.append(1)

        # Determine if we should continue to Stage 2
        if not self._should_run_stage2(text, stage1_spans):
            self._stats['spans_detected'] += len(all_spans)
            return all_spans

        # Stage 2: Detoxify
        stage2_spans = self._run_stage2(text)
        if stage2_spans is not None:
            all_spans.extend(stage2_spans)
            stages_run.append(2)

        # Determine if we should continue to Stage 3
        stage2_confidence = self._get_max_confidence(stage2_spans)
        stage2_types = self._get_toxicity_types(stage2_spans)

        if not self._should_run_stage3(text, stage2_confidence, stage2_types):
            self._stats['spans_detected'] += len(all_spans)
            return all_spans

        # Stage 3: HateBERT
        stage3_spans = self._run_stage3(text)
        if stage3_spans is not None:
            all_spans.extend(stage3_spans)
            stages_run.append(3)

        self._stats['spans_detected'] += len(all_spans)
        return all_spans

    def _run_stage1(self, text: str) -> Optional[List[ToxicSpan]]:
        """Run Stage 1 (Lexical) detection."""
        if self._lexical is None:
            return None

        try:
            return self._lexical.detect(text)
        except Exception as e:
            logger.error(f"Stage 1 (Lexical) failed: {e}")
            return None

    def _run_stage2(self, text: str) -> Optional[List[ToxicSpan]]:
        """Run Stage 2 (Detoxify) detection."""
        if self._detoxify is None:
            return None

        try:
            return self._detoxify.detect(text)
        except Exception as e:
            logger.error(f"Stage 2 (Detoxify) failed: {e}")
            return None

    def _run_stage3(self, text: str) -> Optional[List[ToxicSpan]]:
        """Run Stage 3 (HateBERT) detection."""
        if self._hatebert is None:
            return None

        try:
            return self._hatebert.detect(text)
        except Exception as e:
            logger.error(f"Stage 3 (HateBERT) failed: {e}")
            return None

    def _should_run_stage2(
        self,
        text: str,
        stage1_spans: Optional[List[ToxicSpan]]
    ) -> bool:
        """
        Determine if Stage 2 should run based on Stage 1 results.

        Returns True if:
            - Detoxify is enabled AND
            - (skip_detoxify_if_clean is False OR Stage 1 found something)
        """
        if self._detoxify is None:
            return False

        cascade = self.config.cascade

        # If skip optimization is disabled, always run
        if not cascade.skip_detoxify_if_clean:
            return True

        # If Stage 1 found toxicity, run Stage 2
        if stage1_spans and len(stage1_spans) > 0:
            return True

        # Long texts always get full analysis
        if len(text) >= cascade.text_length_threshold:
            return True

        # Stage 1 was clean and skip is enabled
        logger.debug("Skipping Stage 2: Stage 1 found no toxicity")
        return False

    def _should_run_stage3(
        self,
        text: str,
        stage2_confidence: float,
        stage2_types: Set[ToxicityType]
    ) -> bool:
        """
        Determine if Stage 3 should run based on Stage 2 results.

        Returns True if:
            - HateBERT is enabled AND any of:
                - skip_hatebert_if_detoxify_confident is False
                - Stage 2 confidence is below threshold
                - High-risk types were detected
                - Text is above length threshold
        """
        if self._hatebert is None:
            return False

        cascade = self.config.cascade

        # Long texts always get full analysis
        if len(text) >= cascade.text_length_threshold:
            return True

        # High-risk types always trigger Stage 3
        high_risk_types = cascade.always_run_hatebert_for_types
        if stage2_types & high_risk_types:
            logger.debug(f"Running Stage 3: High-risk types detected: {stage2_types & high_risk_types}")
            return True

        # If skip optimization is disabled, always run
        if not cascade.skip_hatebert_if_detoxify_confident:
            return True

        # If Stage 2 is confident enough, skip Stage 3
        if stage2_confidence >= cascade.detoxify_confidence_threshold:
            logger.debug(
                f"Skipping Stage 3: Stage 2 confidence {stage2_confidence:.2f} "
                f">= threshold {cascade.detoxify_confidence_threshold}"
            )
            return False

        # Stage 2 wasn't confident enough, run Stage 3
        return True

    def _get_max_confidence(self, spans: Optional[List[ToxicSpan]]) -> float:
        """Get maximum confidence from spans."""
        if not spans:
            return 0.0
        return max(s.confidence for s in spans)

    def _get_toxicity_types(self, spans: Optional[List[ToxicSpan]]) -> Set[ToxicityType]:
        """Get unique toxicity types from spans."""
        if not spans:
            return set()
        return {s.toxicity_type for s in spans}

    def process(self, text: str) -> ToxicityResult:
        """
        Full cascade detection pipeline.

        Args:
            text: Input text to analyze

        Returns:
            ToxicityResult with aggregated results from all stages
        """
        if not text or not text.strip():
            return ToxicityResult(text="", is_toxic=False)

        stages_run: List[int] = []
        all_spans: List[ToxicSpan] = []
        all_scores: List[ToxicityScores] = []
        per_stage: Dict[str, ToxicityResult] = {}

        # Stage 1: Lexical
        stage1_result = self._process_stage1(text)
        if stage1_result is not None:
            stages_run.append(1)
            all_spans.extend(stage1_result.spans)
            per_stage["lexical"] = stage1_result

        # Determine if we should continue to Stage 2
        if not self._should_run_stage2(text, stage1_result.spans if stage1_result else None):
            return self._build_result(text, all_spans, all_scores, stages_run, per_stage)

        # Stage 2: Detoxify
        stage2_result = self._process_stage2(text)
        if stage2_result is not None:
            stages_run.append(2)
            all_spans.extend(stage2_result.spans)
            all_scores.append(stage2_result.scores)
            per_stage["detoxify"] = stage2_result

        # Determine if we should continue to Stage 3
        stage2_confidence = stage2_result.confidence if stage2_result else 0.0
        stage2_types = set(stage2_result.toxicity_types_found) if stage2_result else set()

        if not self._should_run_stage3(text, stage2_confidence, stage2_types):
            return self._build_result(text, all_spans, all_scores, stages_run, per_stage)

        # Stage 3: HateBERT
        stage3_result = self._process_stage3(text)
        if stage3_result is not None:
            stages_run.append(3)
            all_spans.extend(stage3_result.spans)
            all_scores.append(stage3_result.scores)
            per_stage["hatebert"] = stage3_result

        return self._build_result(text, all_spans, all_scores, stages_run, per_stage)

    def _process_stage1(self, text: str) -> Optional[ToxicityResult]:
        """Process Stage 1 (Lexical)."""
        if self._lexical is None:
            return None

        try:
            return self._lexical.process(text)
        except Exception as e:
            logger.error(f"Stage 1 (Lexical) processing failed: {e}")
            return None

    def _process_stage2(self, text: str) -> Optional[ToxicityResult]:
        """Process Stage 2 (Detoxify)."""
        if self._detoxify is None:
            return None

        try:
            return self._detoxify.process(text)
        except Exception as e:
            logger.error(f"Stage 2 (Detoxify) processing failed: {e}")
            return None

    def _process_stage3(self, text: str) -> Optional[ToxicityResult]:
        """Process Stage 3 (HateBERT)."""
        if self._hatebert is None:
            return None

        try:
            return self._hatebert.process(text)
        except Exception as e:
            logger.error(f"Stage 3 (HateBERT) processing failed: {e}")
            return None

    def _build_result(
        self,
        text: str,
        spans: List[ToxicSpan],
        scores_list: List[ToxicityScores],
        stages_run: List[int],
        per_stage_results: Optional[Dict[str, ToxicityResult]] = None,
    ) -> ToxicityResult:
        """
        Build aggregated result from all stages.

        Args:
            text: Original text
            spans: Combined spans from all stages
            scores_list: Scores from transformer stages
            stages_run: List of stage numbers that executed
            per_stage_results: Per-stage ToxicityResult keyed by detector name,
                used for weighted confidence aggregation.

        Returns:
            Aggregated ToxicityResult
        """
        # Deduplicate spans (same text range and type)
        unique_spans = self._deduplicate_spans(spans)

        # Aggregate scores
        scores = self._aggregate_scores(scores_list)

        # Calculate overall confidence
        confidence = self._calculate_confidence(
            unique_spans, scores, per_stage_results or {}
        )
        level = self.config.get_level_for_confidence(confidence)
        is_toxic = confidence >= self.config.min_confidence

        # Per-category override: a span whose type has a lower configured
        # threshold flips the record to toxic even when the aggregated
        # confidence is below min_confidence. Protects safety-critical
        # categories from a conservative global operating point.
        category_thresholds = getattr(self.config, "category_thresholds", None) or {}
        if not is_toxic and category_thresholds:
            for span in unique_spans:
                cat_thr = category_thresholds.get(span.toxicity_type)
                if cat_thr is not None and span.confidence >= cat_thr:
                    is_toxic = True
                    level = self.config.get_level_for_confidence(span.confidence)
                    break

        # Filter text if enabled
        # Use word-level lexical spans for redaction when available,
        # instead of whole-text spans from ML detectors (detoxify/hatebert)
        filtered_text = None
        if self.config.filter.enabled and is_toxic:
            redaction_spans = self._select_redaction_spans(unique_spans)
            filtered_text = self.filter_text(text, redaction_spans)

        self._stats['texts_processed'] += 1

        return ToxicityResult(
            text=text if self.config.audit.include_original_text else "",
            is_toxic=is_toxic,
            toxicity_level=level,
            confidence=confidence,
            scores=scores,
            spans=unique_spans,
            filtered_text=filtered_text,
            stats=self.get_stats(),
            cascade_stages_run=stages_run,
        )

    def _deduplicate_spans(self, spans: List[ToxicSpan]) -> List[ToxicSpan]:
        """
        Deduplicate spans that overlap and have the same type.

        When multiple detectors flag the same content, keep the one
        with highest confidence.
        """
        if not spans:
            return []

        # Group by (start, end, type)
        span_map: Dict[tuple, ToxicSpan] = {}

        for span in spans:
            key = (span.start, span.end, span.toxicity_type)

            if key not in span_map:
                span_map[key] = span
            else:
                # Keep higher confidence
                if span.confidence > span_map[key].confidence:
                    span_map[key] = span

        return list(span_map.values())

    def _select_redaction_spans(self, spans: List[ToxicSpan]) -> List[ToxicSpan]:
        """
        Select the best spans for redaction.

        When lexical (word-level) spans exist, prefer them for redaction
        over whole-text spans from ML detectors. This ensures specific
        profanity words get redacted rather than the entire text.

        Falls back to all spans if no lexical spans are present.
        """
        if not spans:
            return []

        lexical_spans = [s for s in spans if s.detector == "lexical"]

        # If lexical found specific words, use those for redaction
        if lexical_spans:
            return lexical_spans

        # No word-level spans available, fall back to all spans
        return spans

    def _aggregate_scores(self, scores_list: List[ToxicityScores]) -> ToxicityScores:
        """
        Aggregate scores from multiple stages using max.

        Args:
            scores_list: List of ToxicityScores from transformer stages

        Returns:
            Aggregated ToxicityScores with max values
        """
        if not scores_list:
            return ToxicityScores()

        return ToxicityScores(
            toxicity=max(s.toxicity for s in scores_list),
            severe_toxicity=max(s.severe_toxicity for s in scores_list),
            identity_attack=max(s.identity_attack for s in scores_list),
            insult=max(s.insult for s in scores_list),
            profanity=max(s.profanity for s in scores_list),
            threat=max(s.threat for s in scores_list),
        )

    def _calculate_confidence(
        self,
        spans: List[ToxicSpan],
        scores: ToxicityScores,
        per_stage: Optional[Dict[str, ToxicityResult]] = None,
    ) -> float:
        """
        Calculate overall confidence from spans and scores.

        Respects ``voting.confidence_aggregation`` on the config:
          - ``"weighted"``: weighted average of per-stage confidences using
            ``voting.detector_weights`` restricted to stages that actually fired,
            then renormalised. This prevents a miscalibrated stage (e.g. a
            HateBERT head with random init) from dominating the ensemble.
          - ``"max"`` (or anything else): legacy max-pool across sources.
        """
        per_stage = per_stage or {}

        # Per-stage confidences derived from the stage's own result.
        stage_confidence: Dict[str, float] = {}
        for name, res in per_stage.items():
            if res is None:
                continue
            conf = float(getattr(res, "confidence", 0.0) or 0.0)
            if conf == 0.0 and res.spans:
                conf = max(s.confidence for s in res.spans)
            stage_confidence[name] = conf

        strategy = (
            getattr(self.config.voting, "confidence_aggregation", "max") or "max"
        ).lower()

        if strategy == "weighted" and stage_confidence:
            weights = dict(self.config.voting.detector_weights or {})
            active = {n: stage_confidence[n] for n in stage_confidence
                      if weights.get(n, 0.0) > 0}
            if active:
                total_w = sum(weights[n] for n in active)
                if total_w > 0:
                    return sum(weights[n] * c for n, c in active.items()) / total_w

        # Fallback: legacy max across span confidences and transformer scores.
        confidences: List[float] = []
        if spans:
            confidences.append(max(s.confidence for s in spans))
        score_confidence = scores.max_score()
        if score_confidence > 0:
            confidences.append(score_confidence)
        if stage_confidence:
            confidences.append(max(stage_confidence.values()))
        return max(confidences) if confidences else 0.0

    def process_batch(self, texts: List[str]) -> List[ToxicityResult]:
        """
        Process multiple texts through cascade.

        Note: Batch processing still applies cascade logic per-text,
        but leverages batch inference within each stage.

        Args:
            texts: List of input texts

        Returns:
            List of ToxicityResult objects
        """
        # For simplicity, process individually
        # Future optimization: batch within stages
        return [self.process(text) for text in texts]

    def _reset_stats(self) -> None:
        """Reset statistics counters."""
        self._stats = {
            'texts_processed': 0,
            'spans_detected': 0,
            'spans_redacted': 0,
            'spans_blocked': 0,
            'by_type': {},
            'by_level': {},
            'stages': {
                'stage1_runs': 0,
                'stage2_runs': 0,
                'stage3_runs': 0,
                'stage2_skipped': 0,
                'stage3_skipped': 0,
            },
        }

    @property
    def is_loaded(self) -> bool:
        """Check if at least one detector is loaded."""
        return any([
            self._lexical is not None,
            self._detoxify is not None and self._detoxify.is_loaded,
            self._hatebert is not None and self._hatebert.is_loaded,
        ])

    @property
    def loaded_stages(self) -> List[int]:
        """Get list of loaded stage numbers."""
        stages = []
        if self._lexical is not None:
            stages.append(1)
        if self._detoxify is not None and self._detoxify.is_loaded:
            stages.append(2)
        if self._hatebert is not None and self._hatebert.is_loaded:
            stages.append(3)
        return stages
