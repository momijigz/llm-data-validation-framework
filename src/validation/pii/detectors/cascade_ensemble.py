"""Cascade Ensemble PII detector with staged detection and early-exit optimization."""

from typing import List, Dict, Set, Optional, Tuple, Any
import logging

from validation.pii.config import PIIDetectorConfig, NERConfig, CascadeConfig
from validation.pii.models import PIIEntity
from validation.pii.enums import PIIType, REGEX_PII_TYPES, NER_PII_TYPES
from .base import BasePIIDetector
from .regex import RegexPIIDetector
from .ner import NERPIIDetector
from .abai import AbAIPIIDetector

logger = logging.getLogger(__name__)


class CascadeEnsembleDetector(BasePIIDetector):
    """
    Cascade Ensemble PII detector with staged detection and early-exit optimization.

    Domain Split:
        - Regex handles: EMAIL, SSN, PHONE, CREDIT_CARD, IBAN, IP (structured PII)
        - NER handles: PERSON, ORGANIZATION, LOCATION, ADDRESS (contextual PII)
        - No overlap between domains = simple merge

    """

    def __init__(self, config: PIIDetectorConfig = None):
        """
        Initialize cascade ensemble detector.

        Args:
            config: Detector configuration with cascade settings
        """
        super().__init__(config)

        self._cascade_config = self.config.cascade
        self._detectors: Dict[str, BasePIIDetector] = {}

        # Default spaCy model
        self._spacy_model = "en_core_web_trf"

        # Initialize all available detectors
        self._initialize_detectors()

        logger.info(
            f"CascadeEnsembleDetector initialized with "
            f"{len(self._detectors)} detectors: {list(self._detectors.keys())}"
        )

    def _initialize_detectors(self) -> None:
        """Initialize all available detectors.

        Cascade tries to initialize all detectors (regex, spaCy, ab-ai).
        Unavailable detectors are skipped with a warning.
        """
        # Regex detector (always available)
        try:
            regex_config = self._build_regex_config()
            self._detectors["regex"] = RegexPIIDetector(regex_config)
            logger.info("Regex detector initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize regex detector: {e}")

        # spaCy NER detector (requires spacy package)
        try:
            spacy_config = self._build_ner_config("spacy", self._spacy_model)
            self._detectors["spacy"] = NERPIIDetector(spacy_config)
            logger.info(f"spaCy NER detector initialized with model: {self._spacy_model}")
        except (ImportError, OSError) as e:
            logger.warning(f"spaCy detector not available: {e}")

        # ab-ai/pii_model detector (requires transformers/torch)
        # Scoped to NER types only — ab-ai lacks a PASSPORT label and misclassifies
        # passport numbers as ACCOUNTNUMBER→CREDIT_CARD. Restricting to NER types
        # ensures regex-domain types (PASSPORT, CREDIT_CARD, etc.) are not returned.
        try:
            ner_types = self.config.enabled_types & NER_PII_TYPES
            ab_ai_config = PIIDetectorConfig(
                name=f"{self.config.name}_abai",
                enabled_types=ner_types,
                min_confidence=self.config.min_confidence,
                anonymization=self.config.anonymization,
                audit=self.config.audit,
                performance=self.config.performance,
                resolve_overlaps=False,
            )
            self._detectors["ab_ai"] = AbAIPIIDetector(ab_ai_config)
            logger.info("ab-ai detector initialized successfully")
        except (ImportError, OSError) as e:
            logger.warning(f"ab-ai detector not available: {e}")

        if not self._detectors:
            raise RuntimeError(
                "No detectors could be initialized. At least one detector must be available."
            )

    def _build_regex_config(self) -> PIIDetectorConfig:
        """Build config for regex detector with only regex types."""
        regex_types = self.config.enabled_types & REGEX_PII_TYPES

        return PIIDetectorConfig(
            name=f"{self.config.name}_regex",
            enabled_types=regex_types,
            min_confidence=self.config.min_confidence,
            anonymization=self.config.anonymization,
            checksums=self.config.checksums,
            audit=self.config.audit,
            performance=self.config.performance,
            resolve_overlaps=False,
        )

    def _build_ner_config(self, backend: str, model: Optional[str]) -> PIIDetectorConfig:
        """Build config for NER detector with only NER types."""
        ner_types = self.config.enabled_types & NER_PII_TYPES

        return PIIDetectorConfig(
            name=f"{self.config.name}_{backend}",
            enabled_types=ner_types,
            min_confidence=self.config.min_confidence,
            anonymization=self.config.anonymization,
            audit=self.config.audit,
            performance=self.config.performance,
            resolve_overlaps=False,
            ner=NERConfig(
                backend=backend,
                model=model,
                enabled=True,
            ),
        )

    def detect(self, text: str) -> List[PIIEntity]:
        """
        Detect PII using cascade mode with staged detection.

        Args:
            text: Input text to scan

        Returns:
            List of PIIEntity objects with cascade metadata
        """
        if not text or not isinstance(text, str):
            return []

        self._stats['texts_processed'] += 1
        return self._detect_cascade(text)

    def _detect_cascade(self, text: str) -> List[PIIEntity]:
        """
        Cascade detection with domain-split architecture.

        Domain Split:
            - Regex handles: EMAIL, SSN, PHONE, CREDIT_CARD, IBAN, IP (structured PII)
            - NER handles: PERSON, ORGANIZATION, LOCATION, ADDRESS (contextual PII)
            - No overlap between domains = simple merge

        Args:
            text: Input text to scan

        Returns:
            List of PIIEntity objects with cascade metadata
        """
        all_entities: List[PIIEntity] = []
        cascade_stats: Dict[str, Any] = {'stages_run': [], 'early_exit': None}

        # ===== STAGE 1: Regex (always runs, <1ms) =====
        # Handles structured PII - these are FINAL (pattern-based, no verification needed)
        regex_entities: List[PIIEntity] = []
        if "regex" in self._detectors:
            try:
                regex_entities = self._detectors["regex"].detect(text)
                all_entities.extend(regex_entities)
                cascade_stats['stages_run'].append('regex')
                logger.debug(f"Cascade stage 1 (regex): {len(regex_entities)} structured PII")
            except Exception as e:
                logger.error(f"Error in cascade stage 1 (regex): {e}")

        # Check if NER types are even requested
        ner_types_requested = bool(self.config.enabled_types & NER_PII_TYPES)
        if not ner_types_requested and self._cascade_config.early_exit:
            cascade_stats['early_exit'] = 'no_ner_types_requested'
            self._stats['cascade'] = cascade_stats
            return self._finalize_cascade_entities(all_entities)

        # ===== STAGE 2: spaCy NER (gatekeeper + detector, ~5ms) =====
        # spaCy serves dual purpose: fast NER detection AND gatekeeper for ab-ai
        spacy_entities: List[PIIEntity] = []
        low_conf: List[PIIEntity] = []
        if "spacy" in self._detectors:
            try:
                spacy_entities = self._detectors["spacy"].detect(text)
                cascade_stats['stages_run'].append('spacy')
                logger.debug(f"Cascade stage 2 (spacy): {len(spacy_entities)} contextual PII")

                # Gatekeeper decision based on spaCy results
                if not spacy_entities and self._cascade_config.early_exit:
                    # No NER entities found - done
                    cascade_stats['early_exit'] = 'spacy_found_nothing'
                    self._stats['cascade'] = cascade_stats
                    return self._finalize_cascade_entities(all_entities)

                # Split by confidence
                high_conf, low_conf = self._split_by_confidence(
                    spacy_entities,
                    self._cascade_config.spacy_confidence_threshold
                )

                # If all spaCy entities are high confidence, we're done (with early exit)
                if not low_conf and self._cascade_config.early_exit:
                    all_entities.extend(high_conf)
                    cascade_stats['early_exit'] = 'spacy_all_confident'
                    self._stats['cascade'] = cascade_stats
                    return self._finalize_cascade_entities(all_entities)

                # When early_exit is enabled: high confidence entities are accepted directly
                # When early_exit is disabled: all entities go through voting
                if self._cascade_config.early_exit:
                    all_entities.extend(high_conf)
                else:
                    # All spaCy entities will go through voting
                    low_conf = spacy_entities

                # Low confidence entities need ab-ai verification
                # Continue to Stage 3...

            except Exception as e:
                logger.error(f"Error in cascade stage 2 (spacy): {e}")
                # If spaCy fails, skip to ab-ai for full NER
                spacy_entities = []
                low_conf = []

        # ===== STAGE 3: ab-ai voting (conditional, GPU, ~15ms) =====
        # Only runs when spaCy found uncertain entities OR spaCy failed
        if "ab_ai" in self._detectors:
            try:
                abai_entities = self._detectors["ab_ai"].detect(text)
                cascade_stats['stages_run'].append('ab_ai')
                logger.debug(f"Cascade stage 3 (ab_ai): {len(abai_entities)} entities for voting")

                # Vote between spaCy and ab-ai for NER entities
                voted_ner = self._vote_ner_entities(
                    spacy_entities,
                    abai_entities,
                    low_conf
                )
                all_entities.extend(voted_ner)

            except Exception as e:
                logger.error(f"Error in cascade stage 3 (ab_ai): {e}")
                # Fallback: include spaCy entities that meet min_confidence
                if spacy_entities:
                    fallback = [e for e in spacy_entities if e.confidence >= self.config.min_confidence]
                    all_entities.extend(fallback)

        self._stats['cascade'] = cascade_stats
        return self._finalize_cascade_entities(all_entities)

    def _vote_ner_entities(
        self,
        spacy_entities: List[PIIEntity],
        abai_entities: List[PIIEntity],
        uncertain_spacy: List[PIIEntity]
    ) -> List[PIIEntity]:
        """
        Vote between spaCy and ab-ai for NER entities.

        Args:
            spacy_entities: All entities from spaCy (for reference)
            abai_entities: All entities from ab-ai
            uncertain_spacy: Low-confidence spaCy entities needing verification

        Returns:
            List of voted NER entities
        """
        result: List[PIIEntity] = []
        used_abai_indices: Set[int] = set()

        # Process uncertain spaCy entities - need ab-ai confirmation
        for spacy_entity in uncertain_spacy:
            confirmed = False
            for i, abai_entity in enumerate(abai_entities):
                if i in used_abai_indices:
                    continue

                if self._entities_overlap(spacy_entity, abai_entity):
                    # Both detectors agree - create voted entity with boosted confidence
                    voted_entity = PIIEntity(
                        text=spacy_entity.text,
                        pii_type=spacy_entity.pii_type,
                        start=spacy_entity.start,
                        end=spacy_entity.end,
                        confidence=self._compute_voted_confidence(
                            spacy_entity.confidence, abai_entity.confidence
                        ),
                        detector="cascade_voted",
                        context=spacy_entity.context,
                        validated=spacy_entity.validated or abai_entity.validated,
                        votes=2,
                        voting_detectors=["spacy", "ab_ai"],
                        individual_confidences={
                            "spacy": spacy_entity.confidence,
                            "ab_ai": abai_entity.confidence
                        },
                    )
                    result.append(voted_entity)
                    used_abai_indices.add(i)
                    confirmed = True
                    break

            # If ab-ai didn't confirm, reject uncertain entity (fails vote)
            if not confirmed:
                logger.debug(
                    f"Rejected uncertain spaCy entity '{spacy_entity.text}' "
                    f"(conf={spacy_entity.confidence:.2f}) - not confirmed by ab-ai"
                )

        # Add ab-ai entities that don't overlap with any spaCy entity
        # These are new detections by ab-ai
        for i, abai_entity in enumerate(abai_entities):
            if i in used_abai_indices:
                continue

            # Check if this ab-ai entity overlaps with ANY spaCy entity (not just uncertain)
            overlaps_spacy = any(
                self._entities_overlap(abai_entity, se) for se in spacy_entities
            )

            if not overlaps_spacy:
                # New detection by ab-ai only - accept if confident enough
                if abai_entity.confidence >= self.config.min_confidence:
                    abai_entity_copy = PIIEntity(
                        text=abai_entity.text,
                        pii_type=abai_entity.pii_type,
                        start=abai_entity.start,
                        end=abai_entity.end,
                        confidence=abai_entity.confidence,
                        detector="ab_ai",
                        context=abai_entity.context,
                        validated=abai_entity.validated,
                        votes=1,
                        voting_detectors=["ab_ai"],
                        individual_confidences={"ab_ai": abai_entity.confidence},
                    )
                    result.append(abai_entity_copy)
                    logger.debug(
                        f"Added ab-ai only entity '{abai_entity.text}' "
                        f"(conf={abai_entity.confidence:.2f})"
                    )

        return result

    def _compute_voted_confidence(self, spacy_conf: float, abai_conf: float) -> float:
        """
        Compute confidence score for voted entity. When both detectors agree, boost confidence since agreement
        increases reliability.

        Args:
            spacy_conf: spaCy confidence score
            abai_conf: ab-ai confidence score

        Returns:
            Combined confidence score (0.0 - 1.0)
        """
        # Average + agreement bonus
        avg = (spacy_conf + abai_conf) / 2
        agreement_bonus = 0.1  # Bonus for detector agreement
        return min(1.0, avg + agreement_bonus)

    def _split_by_confidence(
        self,
        entities: List[PIIEntity],
        threshold: float
    ) -> Tuple[List[PIIEntity], List[PIIEntity]]:
        """
        Split entities into high and low confidence groups.

        Args:
            entities: List of entities to split
            threshold: Confidence threshold

        Returns:
            Tuple of (high_confidence_entities, low_confidence_entities)
        """
        high = [e for e in entities if e.confidence >= threshold]
        low = [e for e in entities if e.confidence < threshold]
        return high, low

    def _finalize_cascade_entities(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """
        Finalize cascade detection results.

        Applies per-type confidence thresholds, resolves overlaps, updates stats,
        and sorts by position.

        Args:
            entities: Detected entities

        Returns:
            Finalized list of entities
        """
        # Apply per-type confidence thresholds as final filter.
        # This is the correct place for per-type filtering because by this point,
        # voted entities have real combined confidence scores (not spaCy's fixed scores).
        if self.config.type_confidence_thresholds:
            entities = [
                e for e in entities
                if e.confidence >= self.config.get_min_confidence(e.pii_type)
            ]

        # Resolve overlaps if configured
        if self.config.resolve_overlaps and entities:
            entities = self._resolve_cascade_overlaps(entities)

        # Update stats
        for entity in entities:
            self._stats['entities_detected'] += 1
            self._update_type_stats(entity.pii_type)

        return sorted(entities, key=lambda e: e.start)

    def _resolve_cascade_overlaps(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """
        Resolve overlapping entities from cascade detection.

        Keeps the entity with highest confidence when overlaps occur.

        Args:
            entities: List of potentially overlapping entities

        Returns:
            List with overlaps resolved
        """
        if not entities:
            return entities

        # Sort by start position, then by confidence (descending)
        sorted_entities = sorted(entities, key=lambda e: (e.start, -e.confidence))

        result: List[PIIEntity] = []
        for entity in sorted_entities:
            # Check if this entity overlaps with any already accepted entity
            overlaps = False
            for accepted in result:
                if self._entities_overlap(entity, accepted):
                    overlaps = True
                    # If this entity has higher confidence, replace
                    if entity.confidence > accepted.confidence:
                        result.remove(accepted)
                        result.append(entity)
                    break

            if not overlaps:
                result.append(entity)

        return result

    def _entities_overlap(self, e1: PIIEntity, e2: PIIEntity) -> bool:
        """Check if two entities overlap in text span."""
        return e1.start < e2.end and e2.start < e1.end

    def _update_type_stats(self, pii_type: PIIType) -> None:
        """Update per-type statistics."""
        type_name = pii_type.value
        if type_name not in self._stats['by_type']:
            self._stats['by_type'][type_name] = 0
        self._stats['by_type'][type_name] += 1

    def get_active_detectors(self) -> List[str]:
        """List active sub-detectors."""
        return list(self._detectors.keys())

    def get_cascade_stats(self) -> Dict[str, Any]:
        """Get cascade-specific statistics."""
        cascade_info = self._stats.get('cascade', {})
        return {
            "enabled": True,
            "early_exit_enabled": self._cascade_config.early_exit,
            "active_detectors": self.get_active_detectors(),
            "stages_run": cascade_info.get('stages_run', []),
            "early_exit_reason": cascade_info.get('early_exit'),
            "spacy_confidence_threshold": self._cascade_config.spacy_confidence_threshold,
        }

    def get_mode(self) -> str:
        """Get current detection mode."""
        return "cascade"
