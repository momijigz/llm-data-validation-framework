"""HateBERT toxicity detector (Stage 3): GroNLP/hateBERT for hate speech detection."""

from typing import List, Dict, Any, Optional
import logging

from .base import BaseToxicityDetector
from validation.toxicity.config import ToxicityDetectorConfig
from validation.toxicity.models import ToxicSpan, ToxicityResult, ToxicityScores
from validation.toxicity.enums import (
    ToxicityType,
    ToxicityLevel,
    MODEL_TOXICITY_TYPES,
)

logger = logging.getLogger(__name__)


class HateBERTToxicityDetector(BaseToxicityDetector):
    """Stage 3: HateBERT-based toxicity cross-validation for high-risk cases."""

    def __init__(self, config: ToxicityDetectorConfig = None):
        super().__init__(config)

        self._model = None
        self._tokenizer = None
        self._model_loaded = False
        self._device = None

        # Only load model if enabled
        if self.config.hatebert.enabled:
            self._load_model()

    def _load_model(self) -> None:
        """Load the HateBERT model and tokenizer."""
        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            model_name = self.config.hatebert.model_name
            device = self.config.hatebert.device

            logger.info(f"Loading HateBERT model: {model_name} on {device}")

            # Determine device
            if device == "cuda" and torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif device == "mps" and torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")

            # Load tokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(model_name)

            # Load model with classification head
            # HateBERT base needs a classification head - we use AutoModelForSequenceClassification
            # which will add a classification layer on top
            # For binary classification (hate/not hate), num_labels=2
            try:
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=2,
                    ignore_mismatched_sizes=True,
                )
            except Exception:
                # Fallback: load as base model with random classification head
                logger.warning(
                    "Loading HateBERT with random classification head. "
                    "For best results, use a fine-tuned model."
                )
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    model_name,
                    num_labels=2,
                    ignore_mismatched_sizes=True,
                )

            self._model.to(self._device)
            self._model.eval()
            self._model_loaded = True

            logger.info(f"HateBERT model loaded successfully on {self._device}")

        except ImportError:
            logger.error(
                "Transformers library not installed. "
                "Install with: pip install transformers torch"
            )
            self._model_loaded = False

        except Exception as e:
            logger.error(f"Failed to load HateBERT model: {e}")
            self._model_loaded = False

    def detect(self, text: str) -> List[ToxicSpan]:
        """Detect toxic content using HateBERT model."""
        if not text or not text.strip():
            return []

        if not self._model_loaded:
            logger.warning("HateBERT model not loaded, skipping detection")
            return []

        spans: List[ToxicSpan] = []

        # Get prediction from model
        confidence, is_hateful = self._predict(text)

        # Only report if above threshold and classified as hateful
        threshold = self.config.hatebert.confidence_threshold
        if is_hateful and confidence >= threshold:
            level = self.config.get_level_for_confidence(confidence)

            span = ToxicSpan(
                text=text,  # HateBERT scores whole text, not spans
                toxicity_type=ToxicityType.HATE_SPEECH,
                start=0,
                end=len(text),
                confidence=confidence,
                level=level,
                detector="hatebert",
                context="",  # Full text analysis, no specific context
                matched_pattern="hate_classification",
            )
            spans.append(span)

            self._stats['spans_detected'] += 1
            self._update_type_stats(ToxicityType.HATE_SPEECH)
            self._update_level_stats(level)

        return spans

    def _predict(self, text: str) -> tuple:
        """Get hate speech prediction from the model. Returns (confidence, is_hateful)."""
        import torch

        try:
            # Handle long texts by chunking
            max_length = self.config.hatebert.max_length
            chunk_size = self.config.hatebert.chunk_size
            chunk_overlap = self.config.hatebert.chunk_overlap

            # Tokenize to check length
            tokens = self._tokenizer.encode(text, add_special_tokens=False)

            if len(tokens) <= max_length - 2:  # Account for [CLS] and [SEP]
                # Text fits in single chunk
                return self._predict_single(text)
            else:
                # Long text - use chunking
                return self._predict_chunked(text, chunk_size, chunk_overlap)

        except Exception as e:
            logger.error(f"HateBERT prediction failed: {e}")
            return 0.0, False

    def _predict_single(self, text: str) -> tuple:
        """Predict on a single text that fits within max_length."""
        import torch

        max_length = self.config.hatebert.max_length

        # Tokenize
        inputs = self._tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        )
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        # Get prediction
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits

            # Apply softmax to get probabilities
            probs = torch.softmax(logits, dim=1)

            # Assuming label 1 = hateful, label 0 = not hateful
            hate_prob = probs[0, 1].item()
            is_hateful = hate_prob > 0.5

        return hate_prob, is_hateful

    def _predict_chunked(
        self,
        text: str,
        chunk_size: int,
        overlap: int
    ) -> tuple:
        """Predict on long text by splitting into overlapping chunks and aggregating max confidence."""
        import torch

        # Tokenize full text
        tokens = self._tokenizer.encode(text, add_special_tokens=False)

        # Calculate chunk boundaries
        chunks = []
        start = 0
        step = chunk_size - overlap

        while start < len(tokens):
            end = min(start + chunk_size, len(tokens))
            chunk_tokens = tokens[start:end]

            # Decode back to text for this chunk
            chunk_text = self._tokenizer.decode(chunk_tokens)
            chunks.append(chunk_text)

            if end >= len(tokens):
                break
            start += step

        # Predict on each chunk
        max_confidence = 0.0
        any_hateful = False

        for chunk_text in chunks:
            confidence, is_hateful = self._predict_single(chunk_text)
            max_confidence = max(max_confidence, confidence)
            if is_hateful:
                any_hateful = True

        return max_confidence, any_hateful

    def process(self, text: str) -> ToxicityResult:
        """Full detection pipeline with hate speech classification."""
        if not text or not text.strip():
            return ToxicityResult(text="", is_toxic=False)

        if not self._model_loaded:
            logger.warning("HateBERT model not loaded, returning empty result")
            return ToxicityResult(
                text=text if self.config.audit.include_original_text else "",
                is_toxic=False,
            )

        # Get prediction
        confidence, is_hateful = self._predict(text)

        # Build ToxicityScores object
        # HateBERT primarily detects hate speech, map to relevant dimensions
        scores = ToxicityScores(
            toxicity=confidence if is_hateful else 0.0,
            severe_toxicity=confidence if is_hateful and confidence > 0.8 else 0.0,
            identity_attack=confidence if is_hateful else 0.0,
            insult=0.0,
            profanity=0.0,
            threat=0.0,
        )

        # Detect spans (threshold filtering)
        spans = self.detect(text)

        # Determine toxicity
        threshold = self.config.hatebert.confidence_threshold
        is_toxic = is_hateful and confidence >= threshold
        level = self.config.get_level_for_confidence(confidence) if is_toxic else ToxicityLevel.NONE

        # Filter text if enabled
        filtered_text = None
        if self.config.filter.enabled and is_toxic:
            filtered_text = self.filter_text(text, spans)

        self._stats['texts_processed'] += 1

        return ToxicityResult(
            text=text if self.config.audit.include_original_text else "",
            is_toxic=is_toxic,
            toxicity_level=level,
            confidence=confidence if is_toxic else 0.0,
            scores=scores,
            spans=spans,
            filtered_text=filtered_text,
            stats=self.get_stats(),
            cascade_stages_run=[3],  # Stage 3
        )

    def process_batch(self, texts: List[str]) -> List[ToxicityResult]:
        """Process multiple texts in batch for efficiency."""
        if not self._model_loaded:
            return [
                ToxicityResult(text="", is_toxic=False)
                for _ in texts
            ]

        results = []
        batch_size = self.config.hatebert.batch_size

        # Process in batches
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_results = self._process_batch_internal(batch)
            results.extend(batch_results)

        return results

    def _process_batch_internal(self, texts: List[str]) -> List[ToxicityResult]:
        """Process a single batch of texts."""
        import torch

        try:
            max_length = self.config.hatebert.max_length
            threshold = self.config.hatebert.confidence_threshold

            # Tokenize batch
            inputs = self._tokenizer(
                texts,
                return_tensors="pt",
                truncation=True,
                max_length=max_length,
                padding=True,
            )
            inputs = {k: v.to(self._device) for k, v in inputs.items()}

            # Get predictions
            with torch.no_grad():
                outputs = self._model(**inputs)
                logits = outputs.logits
                probs = torch.softmax(logits, dim=1)

            results = []
            for idx, text in enumerate(texts):
                hate_prob = probs[idx, 1].item()
                is_hateful = hate_prob > 0.5
                is_toxic = is_hateful and hate_prob >= threshold

                # Build scores
                scores = ToxicityScores(
                    toxicity=hate_prob if is_hateful else 0.0,
                    severe_toxicity=hate_prob if is_hateful and hate_prob > 0.8 else 0.0,
                    identity_attack=hate_prob if is_hateful else 0.0,
                )

                level = self.config.get_level_for_confidence(hate_prob) if is_toxic else ToxicityLevel.NONE

                # Build spans
                spans = []
                if is_toxic:
                    spans.append(ToxicSpan(
                        text=text,
                        toxicity_type=ToxicityType.HATE_SPEECH,
                        start=0,
                        end=len(text),
                        confidence=hate_prob,
                        level=level,
                        detector="hatebert",
                        matched_pattern="hate_classification",
                    ))

                self._stats['texts_processed'] += 1
                self._stats['spans_detected'] += len(spans)

                results.append(ToxicityResult(
                    text=text if self.config.audit.include_original_text else "",
                    is_toxic=is_toxic,
                    toxicity_level=level,
                    confidence=hate_prob if is_toxic else 0.0,
                    scores=scores,
                    spans=spans,
                    cascade_stages_run=[3],
                ))

            return results

        except Exception as e:
            logger.error(f"Batch prediction failed: {e}")
            return [
                ToxicityResult(text="", is_toxic=False)
                for _ in texts
            ]

    def get_raw_score(self, text: str) -> float:
        """Get raw hate speech probability without threshold filtering."""
        if not self._model_loaded:
            return 0.0

        confidence, _ = self._predict(text)
        return confidence

    def is_hateful(self, text: str) -> bool:
        """Quick check if text is classified as hateful above threshold."""
        if not self._model_loaded:
            return False

        confidence, is_hateful = self._predict(text)
        return is_hateful and confidence >= self.config.hatebert.confidence_threshold

    def _reset_stats(self) -> None:
        """Reset statistics counters."""
        self._stats = {
            'texts_processed': 0,
            'spans_detected': 0,
            'spans_redacted': 0,
            'spans_blocked': 0,
            'by_type': {},
            'by_level': {},
            'model_name': self.config.hatebert.model_name,
            'device': self.config.hatebert.device,
        }

    @property
    def is_loaded(self) -> bool:
        """Check if model is loaded and ready."""
        return self._model_loaded
