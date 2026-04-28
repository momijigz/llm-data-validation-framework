"""NER-based PII detector using spaCy/Transformers."""

from typing import List, Dict, Optional, Set
from collections import defaultdict

from validation.pii.config import PIIDetectorConfig, NERConfig
from validation.pii.models import PIIEntity
from validation.pii.enums import PIIType, NER_ENTITY_MAPPING
from .base import BasePIIDetector


class NERPIIDetector(BasePIIDetector):
    """
    NER-based PII detection for contextual entities.
    
    Detects PII that cannot be found with regex:
        - PERSON: Names
        - LOCATION: Places, addresses
        - ORGANIZATION: Company names
        - DATE_CONTEXTUAL: Dates that appear to be personal
    
    Backends:
        - spacy: Fast, lightweight (default)
        - transformers: Higher accuracy, slower
    
    Usage:
        # Default (spaCy)
        detector = NERPIIDetector()
        
        # With transformers
        config = PIIDetectorConfig(
            ner=NERConfig(backend="transformers", model="dslim/bert-base-NER")
        )
        detector = NERPIIDetector(config)
    
    Requirements:
        pip install spacy
        python -m spacy download en_core_web_trf
        
        # For transformers backend:
        pip install transformers torch
    """
    
    def __init__(self, config: PIIDetectorConfig = None):
        """
        Initialize NER detector.
        
        Args:
            config: Detector configuration
        """
        super().__init__(config)
        
        self._ner_config = getattr(self.config, 'ner', NERConfig())
        self._model = None
        self._backend = self._ner_config.backend
        
        # Load model
        self._load_model()
    
    def _load_model(self) -> None:
        """Load NER model based on backend."""
        if self._backend == "spacy":
            self._load_spacy()
        elif self._backend == "transformers":
            self._load_transformers()
        else:
            raise ValueError(f"Unknown backend: {self._backend}")
    
    def _load_spacy(self) -> None:
        """Load spaCy model."""
        try:
            import spacy
        except ImportError:
            raise ImportError(
                "spaCy not installed. Run: pip install spacy && "
                "python -m spacy download en_core_web_trf"
            )
        
        model_name = self._ner_config.model or "en_core_web_trf"
        
        try:
            self._model = spacy.load(model_name)
        except OSError:
            raise OSError(
                f"spaCy model '{model_name}' not found. "
                f"Run: python -m spacy download {model_name}"
            )
    
    def _load_transformers(self) -> None:
        """Load Transformers NER pipeline."""
        try:
            from transformers import pipeline
        except ImportError:
            raise ImportError(
                "Transformers not installed. Run: pip install transformers torch"
            )
        
        model_name = self._ner_config.model or "dslim/bert-base-NER"
        
        self._model = pipeline(
            "ner",
            model=model_name,
            aggregation_strategy="simple",
        )
    
    def detect(self, text: str) -> List[PIIEntity]:
        """
        Detect contextual PII using NER.
        
        Args:
            text: Input text to scan
            
        Returns:
            List of PIIEntity objects
        """
        if not text or not isinstance(text, str):
            return []
        
        self._stats['texts_processed'] += 1
        
        if self._backend == "spacy":
            entities = self._detect_spacy(text)
        else:
            entities = self._detect_transformers(text)
        
        # Filter by enabled types and confidence
        filtered = self._filter_entities(entities)
        
        # Sort by position
        return sorted(filtered, key=lambda e: e.start)
    
    def _detect_spacy(self, text: str) -> List[PIIEntity]:
        """Detect entities using spaCy."""
        doc = self._model(text)
        entities = []
        
        for ent in doc.ents:
            pii_type = self._map_spacy_label(ent.label_)
            
            if pii_type is None:
                continue
            
            entity = PIIEntity(
                text=ent.text,
                pii_type=pii_type,
                start=ent.start_char,
                end=ent.end_char,
                confidence=self._get_spacy_confidence(ent),
                detector="ner_spacy",
                context=self._extract_context(text, ent.start_char, ent.end_char),
                validated=True,
            )
            entities.append(entity)
        
        return entities
    
    def _detect_transformers(self, text: str) -> List[PIIEntity]:
        """Detect entities using Transformers."""
        results = self._model(text)
        entities = []
        
        for item in results:
            pii_type = self._map_transformers_label(item['entity_group'])
            
            if pii_type is None:
                continue
            
            entity = PIIEntity(
                text=item['word'],
                pii_type=pii_type,
                start=item['start'],
                end=item['end'],
                confidence=float(item['score']),
                detector="ner_transformers",
                context=self._extract_context(text, item['start'], item['end']),
                validated=True,
            )
            entities.append(entity)
        
        return entities
    
    def _map_spacy_label(self, label: str) -> Optional[PIIType]:
        """Map spaCy entity label to PIIType."""
        mapping = {
            "PERSON": PIIType.PERSON,
            "PER": PIIType.PERSON,
            "GPE": PIIType.LOCATION,       # Geo-political entity
            "LOC": PIIType.LOCATION,
            "FAC": PIIType.LOCATION,       # Facility
            "ORG": PIIType.ORGANIZATION,
            "DATE": PIIType.DATE_CONTEXTUAL,
}
        return mapping.get(label)
    
    def _map_transformers_label(self, label: str) -> Optional[PIIType]:
        """Map Transformers entity label to PIIType."""
        mapping = {
            "PER": PIIType.PERSON,
            "PERSON": PIIType.PERSON,
            "LOC": PIIType.LOCATION,
            "LOCATION": PIIType.LOCATION,
            "GPE": PIIType.LOCATION,
            "ORG": PIIType.ORGANIZATION,
            "ORGANIZATION": PIIType.ORGANIZATION,
        }
        return mapping.get(label)
    
    def _get_spacy_confidence(self, ent) -> float:
        """
        Get confidence score for spaCy entity.
        
        spaCy doesn't provide per-entity confidence,
        so we use configured defaults.
        """
        confidence_map = {
            PIIType.PERSON: 0.85,
            PIIType.LOCATION: 0.80,
            PIIType.ORGANIZATION: 0.75,
            PIIType.DATE_CONTEXTUAL: 0.60,
        }
        pii_type = self._map_spacy_label(ent.label_)
        return confidence_map.get(pii_type, 0.70)
    
    def _filter_entities(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """Filter entities by enabled types and confidence."""
        filtered = []
        
        for entity in entities:
            # Check if type is enabled
            if entity.pii_type not in self.config.enabled_types:
                continue
            
            # Check confidence threshold
            if entity.confidence < self.config.min_confidence:
                continue
            
            filtered.append(entity)
            self._stats['entities_detected'] += 1
            self._update_type_stats(entity.pii_type)
        
        return filtered
    
    def _update_type_stats(self, pii_type: PIIType) -> None:
        """Update per-type statistics."""
        type_name = pii_type.value
        if type_name not in self._stats['by_type']:
            self._stats['by_type'][type_name] = 0
        self._stats['by_type'][type_name] += 1
    
    def _extract_context(self, text: str, start: int, end: int) -> str:
        """Extract surrounding context."""
        if not self.config.audit.include_context:
            return ""
        
        ctx_chars = self.config.audit.context_chars
        ctx_start = max(0, start - ctx_chars)
        ctx_end = min(len(text), end + ctx_chars)
        
        prefix = "..." if ctx_start > 0 else ""
        suffix = "..." if ctx_end < len(text) else ""
        
        return f"{prefix}{text[ctx_start:ctx_end]}{suffix}"