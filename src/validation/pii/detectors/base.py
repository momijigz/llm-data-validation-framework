"""Base class for PII detectors."""

from abc import abstractmethod
from typing import List, Dict, Any

from validation.base import BaseValidator
from validation.pii.config import PIIDetectorConfig
from validation.pii.models import PIIEntity, DetectionResult, AnonymizationResult
from validation.pii.enums import AnonymizationMethod


class BasePIIDetector(BaseValidator[PIIEntity, DetectionResult]):
    """Abstract base class for all PII detectors."""

    def __init__(self, config: PIIDetectorConfig = None):
        self.config = config or PIIDetectorConfig()
        self._stats: Dict[str, Any] = {}
        self._reset_stats()
    
    @abstractmethod
    def detect(self, text: str) -> List[PIIEntity]:
        """Detect PII entities in text."""
        pass
    
    def process(self, text: str) -> DetectionResult:
        """Full detection pipeline: detect + anonymize."""
        entities = self.detect(text)
        
        anonymized_text = None
        if self.config.anonymization.enabled and entities:
            result = self.anonymize(text, entities)
            anonymized_text = result.anonymized_text
        
        return DetectionResult(
            text=text if self.config.audit.include_original_text else "",
            entities=entities,
            anonymized_text=anonymized_text,
            stats=self.get_stats(),
        )
    
    def anonymize(
        self,
        text: str,
        entities: List[PIIEntity],
        method_override: AnonymizationMethod = None
    ) -> AnonymizationResult:
        """Anonymize detected PII in text."""
        if not entities:
            return AnonymizationResult(
                original_text=text,
                anonymized_text=text,
                entities_processed=0,
                method_used={},
            )
        
        # Sort by position (reverse) to replace from end
        sorted_entities = sorted(entities, key=lambda e: e.start, reverse=True)
        
        anonymized = text
        method_counts: Dict[str, int] = {}
        
        for entity in sorted_entities:
            method = method_override or self.config.anonymization.get_method(entity.pii_type)
            replacement = self._anonymize_entity(entity, method, anonymized)
            
            # Replace in text
            anonymized = anonymized[:entity.start] + replacement + anonymized[entity.end:]
            
            # Track method usage
            method_name = method.value
            method_counts[method_name] = method_counts.get(method_name, 0) + 1
            
            self._stats['entities_anonymized'] += 1
        
        return AnonymizationResult(
            original_text=text if self.config.audit.include_original_text else "",
            anonymized_text=anonymized,
            entities_processed=len(entities),
            method_used=method_counts,
        )
    
    def _anonymize_entity(
        self,
        entity: PIIEntity,
        method: AnonymizationMethod,
        text: str = ""
    ) -> str:
        """Anonymize a single entity, returning the replacement string."""
        if method == AnonymizationMethod.REDACT:
            return self._redact(entity)
        elif method == AnonymizationMethod.HASH:
            return self._hash(entity)
        elif method == AnonymizationMethod.MASK:
            return self._mask(entity)
        elif method == AnonymizationMethod.SUBSTITUTE:
            return self._substitute(entity)
        else:
            return self._redact(entity)
    
    def _redact(self, entity: PIIEntity) -> str:
        """Replace with redaction placeholder."""
        template = self.config.anonymization.redact_format
        return template.format(type=entity.pii_type.value)
    
    def _hash(self, entity: PIIEntity) -> str:
        """Replace with truncated hash."""
        import hashlib
        
        text = entity.text
        salt = self.config.anonymization.hash_salt or ""
        salted = f"{salt}{text}"
        
        algo = self.config.anonymization.hash_algorithm
        if algo == "sha256":
            hashed = hashlib.sha256(salted.encode()).hexdigest()[:16]
        elif algo == "sha512":
            hashed = hashlib.sha512(salted.encode()).hexdigest()[:16]
        else:  # md5
            hashed = hashlib.md5(salted.encode()).hexdigest()[:16]
        
        return f"[{entity.pii_type.value}:{hashed}]"
    
    def _mask(self, entity: PIIEntity) -> str:
        """Partially mask the value."""
        text = entity.text
        char = self.config.anonymization.mask_char
        visible = self.config.anonymization.mask_visible_chars
        position = self.config.anonymization.mask_position
        
        if len(text) <= visible:
            return char * len(text)
        
        masked_len = len(text) - visible
        
        if position == "end":
            return (char * masked_len) + text[-visible:]
        elif position == "start":
            return text[:visible] + (char * masked_len)
        else:  # middle
            half = visible // 2
            remainder = visible - half
            return text[:half] + (char * masked_len) + text[-remainder:]
    
    def _substitute(self, entity: PIIEntity) -> str:
        """Replace with synthetic data (random generation)."""
        from validation.pii.patterns import pii_generators

        return pii_generators.generate(entity.pii_type, entity.text)

    def _reset_stats(self) -> None:
        """Reset statistics counters."""
        self._stats = {
            'texts_processed': 0,
            'entities_detected': 0,
            'entities_anonymized': 0,
            'by_type': {},
            'by_method': {},
        }
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return self._stats.copy()


