
"""Regex-based PII detector implementation."""

import re
from typing import List, Dict, Optional
from collections import defaultdict

from validation.pii.config import PIIDetectorConfig
from validation.pii.models import PIIEntity
from validation.pii.enums import PIIType
from validation.pii.patterns import PATTERNS, CONFIDENCE_SCORES
from validation.pii.validators import PIIValidators
from .base import BasePIIDetector


class RegexPIIDetector(BasePIIDetector):
    """
    Regex-based PII detection.
    
    Uses pattern matching with:
        - Pre-compiled regex patterns
        - Checksum validation (Luhn, IBAN)
        - Confidence scoring
        - Overlap resolution
    """
    
    def __init__(self, config: PIIDetectorConfig = None):
        """
        Initialize regex detector.
        
        Args:
            config: Detector configuration
        """
        super().__init__(config)
        
        # Initialize validators
        self._validators = PIIValidators(self.config.checksums)
        
        # Compile patterns for enabled types
        self._compiled_patterns: Dict[PIIType, re.Pattern] = {}
        self._compile_patterns()
    
    def _compile_patterns(self) -> None:
        """Pre-compile regex patterns for enabled PII types."""
        flags = 0 if self.config.case_sensitive else re.IGNORECASE
        
        for pii_type in self.config.enabled_types:
            pattern = PATTERNS.get(pii_type)
            if pattern:
                # IBAN always case-insensitive
                type_flags = re.IGNORECASE if pii_type == PIIType.IBAN else flags
                self._compiled_patterns[pii_type] = re.compile(pattern, type_flags)
    
    def detect(self, text: str) -> List[PIIEntity]:
        """
        Detect PII entities using regex patterns.
        
        Args:
            text: Input text to scan
            
        Returns:
            List of PIIEntity objects sorted by position
        """
        if not text or not isinstance(text, str):
            return []
        
        self._stats['texts_processed'] += 1
        entities: List[PIIEntity] = []
        
        # Scan with each pattern
        for pii_type, pattern in self._compiled_patterns.items():
            for match in pattern.finditer(text):
                # Safety limit
                if len(entities) >= self.config.max_entities_per_text:
                    break
                
                entity = self._create_entity(text, match, pii_type)
                
                # Apply confidence threshold
                if entity.confidence >= self.config.min_confidence:
                    entities.append(entity)
                    self._stats['entities_detected'] += 1
                    self._update_type_stats(pii_type)
        
        # Resolve overlaps
        if self.config.resolve_overlaps:
            entities = self._resolve_overlaps(entities)
        
        # Sort by position
        return sorted(entities, key=lambda e: e.start)
    
    def _create_entity(
        self,
        text: str,
        match: re.Match,
        pii_type: PIIType
    ) -> PIIEntity:
        """
        Create PIIEntity from regex match.
        
        Args:
            text: Source text
            match: Regex match object
            pii_type: Type of PII detected
            
        Returns:
            PIIEntity with validation applied
        """
        matched_text = match.group(0)
        start, end = match.span()
        
        # Get base confidence
        base_confidence = CONFIDENCE_SCORES.get(pii_type, 0.8)
        
        # Run validation
        is_valid, adjusted_confidence = self._validators.validate(
            matched_text, pii_type, base_confidence
        )
        
        # Extract context
        context = self._extract_context(text, start, end)
        
        return PIIEntity(
            text=matched_text,
            pii_type=pii_type,
            start=start,
            end=end,
            confidence=adjusted_confidence,
            detector="regex",
            context=context,
            validated=is_valid,
        )
    
    def _extract_context(self, text: str, start: int, end: int) -> str:
        """
        Extract surrounding context for audit trail.
        
        Args:
            text: Source text
            start: Entity start position
            end: Entity end position
            
        Returns:
            Context string with ellipsis markers
        """
        if not self.config.audit.include_context:
            return ""
        
        ctx_chars = self.config.audit.context_chars
        ctx_start = max(0, start - ctx_chars)
        ctx_end = min(len(text), end + ctx_chars)
        
        prefix = "..." if ctx_start > 0 else ""
        suffix = "..." if ctx_end < len(text) else ""
        
        return f"{prefix}{text[ctx_start:ctx_end]}{suffix}"
    
    def _resolve_overlaps(self, entities: List[PIIEntity]) -> List[PIIEntity]:
        """
        Remove overlapping entities, keeping highest confidence.
        
        Args:
            entities: List of detected entities
            
        Returns:
            Filtered list with no overlaps
        """
        if not entities:
            return []
        
        # Sort by start position, then by confidence (desc)
        sorted_entities = sorted(
            entities,
            key=lambda e: (e.start, -e.confidence)
        )
        
        resolved: List[PIIEntity] = []
        last_end = -1
        
        for entity in sorted_entities:
            if entity.start >= last_end:
                # No overlap
                resolved.append(entity)
                last_end = entity.end
            elif resolved and entity.confidence > resolved[-1].confidence:
                # Overlap but higher confidence — replace
                if entity.start < resolved[-1].end:
                    resolved[-1] = entity
                    last_end = entity.end
        
        return resolved
    
    def _update_type_stats(self, pii_type: PIIType) -> None:
        """Update per-type statistics."""
        type_name = pii_type.value
        if type_name not in self._stats['by_type']:
            self._stats['by_type'][type_name] = 0
        self._stats['by_type'][type_name] += 1
    
    # =========================================================================
    # CONFIGURATION
    # =========================================================================
    
    def update_config(self, config: PIIDetectorConfig) -> None:
        """
        Update configuration and recompile patterns.
        
        Args:
            config: New configuration
        """
        self.config = config
        self._validators = PIIValidators(config.checksums)
        self._compile_patterns()
    
    def get_enabled_types(self) -> List[PIIType]:
        """Get list of enabled PII types."""
        return list(self._compiled_patterns.keys())
    
