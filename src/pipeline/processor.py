"""Data processor for LLM training pipeline."""

from typing import Dict, Any
import logging

from validation.pii import (
    RegexPIIDetector,
    NERPIIDetector,
    AbAIPIIDetector,
    PIIDetectorConfig,
    PIIEntity,
    DetectionResult,
)
from validation.pii.detectors.cascade_ensemble import CascadeEnsembleDetector
from .models import DataRecord, ProcessedRecord, RecordAction, RecordStatus
from .config import PipelineConfig, ActionPolicy


logger = logging.getLogger(__name__)


class PIIProcessor:
    """PII processing stage for LLM training pipeline."""

    def __init__(self, config: PipelineConfig = None):
        self.config = config or PipelineConfig()
        self._detector = self._create_detector()
        self._policy = self.config.action_policy
        
        # Statistics
        self._stats = {
            'records_processed': 0,
            'records_clean': 0,
            'records_anonymized': 0,
            'records_removed': 0,
            'records_flagged': 0,
            'records_error': 0,
            'pii_detected': 0,
            'pii_by_type': {},
        }
    
    def _create_detector(self):
        """Create PII detector based on config."""
        detector_map = {
            "regex": RegexPIIDetector,
            "ner": NERPIIDetector,
            "abai": AbAIPIIDetector,
            "cascade_ensemble": CascadeEnsembleDetector,
        }

        detector_class = detector_map.get(self.config.detector_type, CascadeEnsembleDetector)
        return detector_class(self.config.pii_config)
    
    def process_record(self, record: DataRecord) -> ProcessedRecord:
        """Process a single record."""
        try:
            # Step 1: Detect PII
            detection_result = self._detector.process(record.text)
            
            # Step 2: Determine action
            action = self._determine_action(detection_result)
            
            # Step 3: Apply action
            cleaned_text, status = self._apply_action(
                record.text, 
                detection_result, 
                action
            )
            
            # Step 4: Build result
            processed = ProcessedRecord(
                original=record,
                cleaned_text=cleaned_text,
                action=action,
                status=status,
                detections={"pii": detection_result.entities},
                audit={
                    "detector": self.config.detector_type,
                    "config": self.config.pii_config.name,
                    "pii_count": detection_result.pii_count,
                }
            )
            
            # Update stats
            self._update_stats(processed)
            
            return processed
            
        except Exception as e:
            logger.error(f"Error processing record {record.id}: {e}")
            return ProcessedRecord(
                original=record,
                cleaned_text="",
                action=RecordAction.REMOVE,
                status=RecordStatus.ERROR,
                audit={"error": str(e)},
            )
    
    def _determine_action(self, result: DetectionResult) -> RecordAction:
        """Determine action based on detection result and policy."""
        if not result.has_pii:
            return RecordAction.PASS
        
        entities = result.entities
        
        # Check removal threshold
        if len(entities) > self._policy.removal_threshold:
            return RecordAction.REMOVE
        
        # Check for high-risk PII
        high_risk_found = any(
            e.pii_type in self._policy.high_risk_types
            for e in entities
        )
        
        if high_risk_found:
            if self._policy.high_risk_action == "remove":
                return RecordAction.REMOVE
            elif self._policy.high_risk_action == "flag":
                return RecordAction.FLAG
        
        # Check confidence threshold
        if self._policy.flag_uncertain:
            low_confidence = any(
                e.confidence < self._policy.confidence_threshold
                for e in entities
            )
            if low_confidence:
                return RecordAction.FLAG
        
        # Check ignored types
        non_ignored = [
            e for e in entities 
            if e.pii_type not in self._policy.ignore_types
        ]
        
        if not non_ignored:
            return RecordAction.PASS
        
        # Default action
        action_map = {
            "anonymize": RecordAction.ANONYMIZE,
            "remove": RecordAction.REMOVE,
            "flag": RecordAction.FLAG,
            "pass": RecordAction.PASS,
        }
        
        return action_map.get(self._policy.default_action, RecordAction.ANONYMIZE)
    
    def _apply_action(
        self,
        text: str,
        result: DetectionResult,
        action: RecordAction
    ) -> tuple:
        """Apply action and return (cleaned_text, status)."""
        if action == RecordAction.PASS:
            return text, RecordStatus.PROCESSED
        
        elif action == RecordAction.REMOVE:
            return "", RecordStatus.REMOVED
        
        elif action == RecordAction.FLAG:
            # Anonymize but mark for review (only if anonymization is enabled)
            if result.anonymized_text and self.config.pii_config.anonymization.enabled:
                return result.anonymized_text, RecordStatus.FLAGGED
            return text, RecordStatus.FLAGGED
        
        elif action == RecordAction.ANONYMIZE:
            if result.anonymized_text:
                return result.anonymized_text, RecordStatus.PROCESSED
            # If anonymization is disabled, return original text
            if not self.config.pii_config.anonymization.enabled:
                return text, RecordStatus.PROCESSED
            # Fallback: run anonymization
            anon_result = self._detector.anonymize(text, result.entities)
            return anon_result.anonymized_text, RecordStatus.PROCESSED
        
        return text, RecordStatus.PROCESSED

    def _update_stats(self, processed: ProcessedRecord) -> None:
        """Update processing statistics."""
        self._stats['records_processed'] += 1
        
        if processed.action == RecordAction.PASS:
            self._stats['records_clean'] += 1
        elif processed.action == RecordAction.ANONYMIZE:
            self._stats['records_anonymized'] += 1
        elif processed.action == RecordAction.REMOVE:
            self._stats['records_removed'] += 1
        elif processed.action == RecordAction.FLAG:
            self._stats['records_flagged'] += 1
        
        if processed.status == RecordStatus.ERROR:
            self._stats['records_error'] += 1
        
        # PII stats
        pii_count = processed.pii_count
        self._stats['pii_detected'] += pii_count
        
        for entity in processed.detections.get('pii', []):
            pii_type = entity.pii_type.value
            if pii_type not in self._stats['pii_by_type']:
                self._stats['pii_by_type'][pii_type] = 0
            self._stats['pii_by_type'][pii_type] += 1
    
    def get_stats(self) -> Dict[str, Any]:
        """Get processing statistics."""
        return self._stats.copy()