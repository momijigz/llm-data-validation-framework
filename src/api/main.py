"""FastAPI application for PII detection service."""

import json
import logging
import queue
import tempfile
from typing import List, Dict, Any, Generator

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse

from .schemas import (
    PIIConfigRequest,
    ProcessingResponse,
    ProcessingStats,
    RecordResult,
    PIIEntitySchema,
    ToxicSpanSchema,
    ToxicityResultSchema,
    HealthResponse,
    ConfigPresetsResponse,
    PIITypeEnum,
    DetectorTypeEnum,
    AnonymizationMethodEnum,
    ToxicityPresetEnum,
)

import sys
from pathlib import Path as PathlibPath
src_path = str(PathlibPath(__file__).parent.parent)
if src_path not in sys.path:
    sys.path.insert(0, src_path)

from pipeline.processor import PIIProcessor
from pipeline.config import PipelineConfig, ActionPolicy
from pipeline.models import DataRecord
from validation.pii.config import (
    PIIDetectorConfig,
    AnonymizationConfig,
    ChecksumConfig,
)
from validation.pii.enums import PIIType, AnonymizationMethod
from validation.toxicity import LexicalToxicityDetector
from validation.toxicity.detectors.cascade import CascadeToxicityDetector
from validation.toxicity.config import ToxicityDetectorConfig, HateBERTConfig
from validation.deduplication.detectors.exact import ExactDeduplicator
from validation.deduplication.detectors.fuzzy import MinHashDeduplicator
from validation.deduplication.detectors.semantic import SemanticDeduplicator
from validation.deduplication.detectors.cascade import CascadeDeduplicator
from validation.deduplication.config import (
    DeduplicationConfig as ExactDeduplicationConfig,
    MinHashConfig,
    SemanticConfig,
    SimilarityMetric,
    CascadeDeduplicationConfig,
    TokenizationMethod,
    NormalizationMethod as DeduplicationNormMethod,
    HashAlgorithm,
)
from utils.detector_check import check_all_detectors, print_detector_status

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class _SSELogCapture(logging.Handler):
    """Captures log records from backend loggers into a queue for SSE streaming."""

    _LEVEL_MAP = {
        logging.DEBUG: "info",
        logging.INFO: "info",
        logging.WARNING: "warn",
        logging.ERROR: "error",
        logging.CRITICAL: "error",
    }

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.log_queue: queue.Queue[dict] = queue.Queue()

    def emit(self, record: logging.LogRecord) -> None:
        level = self._LEVEL_MAP.get(record.levelno, "info")
        self.log_queue.put({"level": level, "message": self.format(record)})

    def flush_events(self) -> Generator[str, None, None]:
        """Yield all queued log records as SSE events, then clear the queue."""
        while not self.log_queue.empty():
            try:
                entry = self.log_queue.get_nowait()
                yield _log_event(entry["level"], entry["message"])
            except queue.Empty:
                break

# Check detector availability at startup
_detector_status = check_all_detectors()
print_detector_status()


def anonymize_toxic_spans(text: str, toxic_spans: List[Any], method: str = "redact") -> str:
    """Anonymize toxic content in text based on detected spans."""
    if not toxic_spans:
        return text

    # Sort by position (reverse) to replace from end
    sorted_spans = sorted(toxic_spans, key=lambda s: s.start, reverse=True)

    anonymized = text
    for span in sorted_spans:
        if method == "mask":
            replacement = "*" * len(span.text)
        elif method == "remove":
            replacement = ""
        else:
            replacement = "[REDACTED]"

        anonymized = anonymized[:span.start] + replacement + anonymized[span.end:]

    return anonymized


def combine_pii_and_toxic_redactions(
    original_text: str,
    pii_entities_raw: List[Any],
    processor,
    toxic_spans: List[Any],
    toxic_method: str,
) -> str:
    """Apply both PII and toxicity redactions to the original text simultaneously.

    Both PII entities and toxic spans have start/end positions referencing the
    original text, so they can be merged and applied in a single reverse pass
    without offset drift.
    """
    replacements: List[tuple] = []  # (start, end, replacement)

    # Collect PII replacements from the processor's detector
    if processor and pii_entities_raw:
        detector = processor._detector
        for entity in pii_entities_raw:
            method = detector.config.anonymization.get_method(entity.pii_type)
            replacement = detector._anonymize_entity(entity, method, original_text)
            replacements.append((entity.start, entity.end, replacement))

    # Collect toxic replacements
    for span in toxic_spans:
        if toxic_method == "mask":
            replacement = "*" * len(span.text)
        elif toxic_method == "remove":
            replacement = ""
        else:
            replacement = "[REDACTED]"
        replacements.append((span.start, span.end, replacement))

    if not replacements:
        return original_text

    # Sort reverse by start position so we replace from end to start
    replacements.sort(key=lambda r: r[0], reverse=True)

    # Apply replacements, skipping overlapping spans
    result = original_text
    last_start = len(original_text)
    for start, end, replacement in replacements:
        if end > last_start:
            continue  # overlaps with an already-processed span
        result = result[:start] + replacement + result[end:]
        last_start = start

    return result


app = FastAPI(
    title="PII Detection API",
    description="API for detecting and anonymizing PII in text data",
    version="1.0.0",
)

# CORS middleware for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify exact origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Store for processing jobs (in production, use Redis or database)
processing_jobs: Dict[str, Dict[str, Any]] = {}


def build_pii_config(request: PIIConfigRequest) -> PIIDetectorConfig:
    """Build PIIDetectorConfig from API request."""
    # Check for preset first
    if request.preset:
        preset_map = {
            "gdpr": PIIDetectorConfig.gdpr_preset,
            "ccpa": PIIDetectorConfig.ccpa_preset,
            "hipaa": PIIDetectorConfig.hipaa_preset,
            "high_recall": PIIDetectorConfig.high_recall,
            "high_precision": PIIDetectorConfig.high_precision,
            "cascade": PIIDetectorConfig.cascade_preset,
            "cascade_fast": PIIDetectorConfig.cascade_fast_preset,
        }
        if request.preset in preset_map:
            return preset_map[request.preset]()

    # Build custom config
    enabled_types = None
    if request.enabled_types:
        enabled_types = {PIIType(t.value) for t in request.enabled_types}
    else:
        enabled_types = set(PIIType)

    # Convert string to AnonymizationMethod enum
    method_str = request.anonymization.default_method.value
    method_map = {m.value: m for m in AnonymizationMethod}
    default_method = method_map.get(method_str, AnonymizationMethod.REDACT)

    anonymization = AnonymizationConfig(
        enabled=request.anonymization.enabled,
        default_method=default_method,
        hash_algorithm=request.anonymization.hash_algorithm,
        hash_salt=request.anonymization.hash_salt,
        mask_char=request.anonymization.mask_char,
        mask_visible_chars=request.anonymization.mask_visible_chars,
        mask_position=request.anonymization.mask_position,
        redact_format=request.anonymization.redact_format,
    )

    checksums = ChecksumConfig(
        enabled=request.checksums.enabled,
        luhn_check=request.checksums.luhn_check,
        iban_check=request.checksums.iban_check,
        validation_pass_boost=request.checksums.validation_pass_boost,
        validation_fail_penalty=request.checksums.validation_fail_penalty,
    )

    return PIIDetectorConfig(
        name=request.name,
        min_confidence=request.min_confidence,
        enabled_types=enabled_types,
        anonymization=anonymization,
        checksums=checksums,
    )


def build_action_policy(request: PIIConfigRequest) -> ActionPolicy:
    """Build ActionPolicy from API request."""
    high_risk_types = {PIIType(t.value) for t in request.action_policy.high_risk_types}

    return ActionPolicy(
        default_action=request.action_policy.default_action.value,
        high_risk_types=high_risk_types,
        high_risk_action=request.action_policy.high_risk_action,
        removal_threshold=request.action_policy.removal_threshold,
        confidence_threshold=request.action_policy.confidence_threshold,
        flag_uncertain=request.action_policy.flag_uncertain,
    )


def build_pipeline_config(request: PIIConfigRequest) -> PipelineConfig:
    """Build PipelineConfig from API request."""
    pii_config = build_pii_config(request)
    action_policy = build_action_policy(request)

    return PipelineConfig(
        name="api_pipeline",
        detector_type=request.detector_type.value,
        pii_config=pii_config,
        action_policy=action_policy,
    )


def build_deduplication_detector(request: PIIConfigRequest):
    """Build deduplication detector from API request."""
    dedup_config = request.deduplication
    if not dedup_config.enabled:
        return None

    # Map normalization method
    norm_map = {
        "none": DeduplicationNormMethod.NONE,
        "lowercase": DeduplicationNormMethod.LOWERCASE,
        "whitespace": DeduplicationNormMethod.WHITESPACE,
        "full": DeduplicationNormMethod.FULL,
    }
    normalization = norm_map.get(dedup_config.normalization.value, DeduplicationNormMethod.FULL)

    dedup_type = getattr(dedup_config, 'dedup_type', None)
    if dedup_type and dedup_type.value == 'fuzzy':
        # Build fuzzy (MinHash) deduplication config
        fuzzy = getattr(dedup_config, 'fuzzy', None)
        if fuzzy:
            tok_map = {
                "words": TokenizationMethod.WORDS,
                "ngrams": TokenizationMethod.NGRAMS,
                "shingles": TokenizationMethod.SHINGLES,
            }
            tokenization = tok_map.get(fuzzy.tokenization.value, TokenizationMethod.WORDS)

            config = MinHashConfig(
                num_perm=fuzzy.num_perm,
                threshold=fuzzy.threshold,
                tokenization=tokenization,
                ngram_size=fuzzy.ngram_size,
                normalization=normalization,
                case_sensitive=dedup_config.case_sensitive,
                ignore_whitespace=dedup_config.ignore_whitespace,
            )
        else:
            config = MinHashConfig(
                normalization=normalization,
                case_sensitive=dedup_config.case_sensitive,
                ignore_whitespace=dedup_config.ignore_whitespace,
            )
        return MinHashDeduplicator(config)
    elif dedup_type and dedup_type.value == 'semantic':
        # Build semantic (SBERT) deduplication config
        semantic = getattr(dedup_config, 'semantic', None)
        if semantic:
            metric_map = {
                "cosine": SimilarityMetric.COSINE,
                "euclidean": SimilarityMetric.EUCLIDEAN,
                "dot_product": SimilarityMetric.DOT_PRODUCT,
            }
            similarity_metric = metric_map.get(
                semantic.similarity_metric.value,
                SimilarityMetric.COSINE
            )

            config = SemanticConfig(
                model_name=semantic.model_name,
                threshold=semantic.threshold,
                similarity_metric=similarity_metric,
                use_gpu=semantic.use_gpu,
                embedding_batch_size=semantic.embedding_batch_size,
            )
        else:
            config = SemanticConfig()
        return SemanticDeduplicator(config)
    elif dedup_type and dedup_type.value == 'cascade':
        # Build cascade deduplication (exact -> fuzzy -> semantic)
        cascade = getattr(dedup_config, 'cascade', None)

        # Exact config
        hash_algo_map = {
            "sha256": HashAlgorithm.SHA256,
            "xxhash": HashAlgorithm.XXHASH,
        }
        hash_algorithm = hash_algo_map.get(dedup_config.hash_algorithm.value, HashAlgorithm.XXHASH)
        exact_cfg = ExactDeduplicationConfig(
            hash_algorithm=hash_algorithm,
            normalization=normalization,
            case_sensitive=dedup_config.case_sensitive,
            ignore_whitespace=dedup_config.ignore_whitespace,
        )

        # Fuzzy config
        fuzzy = getattr(dedup_config, 'fuzzy', None)
        if fuzzy:
            tok_map = {
                "words": TokenizationMethod.WORDS,
                "ngrams": TokenizationMethod.NGRAMS,
                "shingles": TokenizationMethod.SHINGLES,
            }
            tokenization = tok_map.get(fuzzy.tokenization.value, TokenizationMethod.NGRAMS)
            fuzzy_cfg = MinHashConfig(
                num_perm=fuzzy.num_perm,
                threshold=fuzzy.threshold,
                tokenization=tokenization,
                ngram_size=fuzzy.ngram_size,
                normalization=normalization,
                case_sensitive=dedup_config.case_sensitive,
                ignore_whitespace=dedup_config.ignore_whitespace,
            )
        else:
            fuzzy_cfg = MinHashConfig(normalization=normalization)

        # Semantic config
        semantic = getattr(dedup_config, 'semantic', None)
        if semantic:
            metric_map = {
                "cosine": SimilarityMetric.COSINE,
                "euclidean": SimilarityMetric.EUCLIDEAN,
                "dot_product": SimilarityMetric.DOT_PRODUCT,
            }
            similarity_metric = metric_map.get(
                semantic.similarity_metric.value,
                SimilarityMetric.COSINE,
            )
            semantic_cfg = SemanticConfig(
                model_name=semantic.model_name,
                threshold=semantic.threshold,
                similarity_metric=similarity_metric,
                use_gpu=semantic.use_gpu,
                embedding_batch_size=semantic.embedding_batch_size,
            )
        else:
            semantic_cfg = SemanticConfig()

        cascade_cfg = CascadeDeduplicationConfig(
            exact_enabled=cascade.exact_enabled if cascade else True,
            fuzzy_enabled=cascade.fuzzy_enabled if cascade else True,
            semantic_enabled=cascade.semantic_enabled if cascade else True,
            skip_fuzzy_if_exact_clean=cascade.skip_fuzzy_if_exact_clean if cascade else False,
            skip_semantic_if_fuzzy_confident=cascade.skip_semantic_if_fuzzy_confident if cascade else True,
            fuzzy_confidence_threshold=cascade.fuzzy_confidence_threshold if cascade else 0.95,
            exact_config=exact_cfg,
            fuzzy_config=fuzzy_cfg,
            semantic_config=semantic_cfg,
        )
        return CascadeDeduplicator(cascade_cfg)
    else:
        # Build exact deduplication config
        hash_algo_map = {
            "sha256": HashAlgorithm.SHA256,
            "xxhash": HashAlgorithm.XXHASH,
        }
        hash_algorithm = hash_algo_map.get(dedup_config.hash_algorithm.value, HashAlgorithm.SHA256)

        config = ExactDeduplicationConfig(
            hash_algorithm=hash_algorithm,
            normalization=normalization,
            case_sensitive=dedup_config.case_sensitive,
            ignore_whitespace=dedup_config.ignore_whitespace,
        )
        return ExactDeduplicator(config)


def process_records(records: List[Dict[str, Any]], config: PIIConfigRequest) -> ProcessingResponse:
    """Process a list of records through the PII pipeline."""
    from .schemas import DeduplicationRecordResultSchema, DuplicateGroupSchema

    # Initialize deduplication detector if enabled
    dedup_detector = None
    dedup_stats = {"records_deduplicated": 0, "duplicate_groups": 0, "dedup_method": None}
    kept_record_ids = set()
    dedup_record_info: Dict[str, Dict[str, Any]] = {}  # record_id -> dedup info
    duplicate_groups_list: List[DuplicateGroupSchema] = []
    record_texts: Dict[str, str] = {}  # record_id -> text for group display

    if config.deduplication.enabled:
        try:
            dedup_detector = build_deduplication_detector(config)
            dedup_type = getattr(config.deduplication, 'dedup_type', None)
            dedup_stats["dedup_method"] = dedup_type.value if dedup_type else "exact"

            # Process all records for deduplication first
            dedup_records = [(r.get("id", str(i)), r.get("text", "")) for i, r in enumerate(records)]
            for record_id, text in dedup_records:
                record_texts[record_id] = text

            dedup_result = dedup_detector.process_batch(dedup_records)

            kept_record_ids = set(dedup_result.kept_ids)
            dedup_stats["records_deduplicated"] = len(dedup_result.removed_ids)

            # Build deduplication info for each record
            for dup_record in dedup_result.result.duplicates:
                dedup_record_info[dup_record.record_id] = {
                    "is_duplicate": dup_record.is_duplicate,
                    "duplicate_of": dup_record.original_id,
                    "duplicate_group_id": dup_record.content_hash,
                    "occurrence_count": dup_record.occurrence_count,
                    "similarity_score": getattr(dup_record, 'similarity_score', None),
                }

            # Build duplicate groups for UI (only groups with duplicates)
            for hash_val, ids in dedup_result.hash_to_ids.items():
                if len(ids) > 1:
                    original_id = ids[0]  # First occurrence is the original
                    duplicate_ids = ids[1:]  # Rest are duplicates
                    duplicate_groups_list.append(DuplicateGroupSchema(
                        group_id=hash_val[:16] if hash_val else str(len(duplicate_groups_list)),
                        original_id=original_id,
                        original_text=record_texts.get(original_id, "")[:500],  # Limit text length
                        duplicate_ids=duplicate_ids,
                        count=len(ids),
                    ))

            dedup_stats["duplicate_groups"] = len(duplicate_groups_list)
        except Exception as e:
            logger.warning(f"Failed to initialize deduplication detector: {e}")

    processor = None
    if config.pii_enabled:
        pipeline_config = build_pipeline_config(config)

        try:
            processor = PIIProcessor(pipeline_config)
        except ImportError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Detector '{config.detector_type.value}' requires additional dependencies: {e}"
            )
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to initialize detector '{config.detector_type.value}': {e}"
            )

    # Initialize toxicity detector if enabled
    toxicity_detector = None
    if config.toxicity.enabled:
        try:
            preset = config.toxicity.preset.value
            device = config.toxicity.device if hasattr(config.toxicity, 'device') else "cpu"
            if preset == "nuanced":
                toxicity_config = ToxicityDetectorConfig.nuanced_preset()
                toxicity_config.detoxify.device = device
                toxicity_detector = CascadeToxicityDetector(toxicity_config)
            elif preset == "hatebert":
                toxicity_config = ToxicityDetectorConfig.hatebert_preset()
                toxicity_config.hatebert.device = device
                toxicity_detector = CascadeToxicityDetector(toxicity_config)
            elif preset == "cascade":
                toxicity_config = ToxicityDetectorConfig.nuanced_preset()
                toxicity_config.name = "cascade"
                toxicity_config.detoxify.device = device
                toxicity_config.hatebert = HateBERTConfig(enabled=True, model_name="unitary/toxic-bert", confidence_threshold=0.5, device=device)
                toxicity_config.cascade.skip_hatebert_if_detoxify_confident = False
                toxicity_detector = CascadeToxicityDetector(toxicity_config)
            else:
                toxicity_detector = LexicalToxicityDetector()
        except Exception as e:
            logger.warning(f"Failed to initialize toxicity detector: {e}")

    results: List[RecordResult] = []
    toxicity_stats = {"records_with_toxicity": 0, "toxicity_by_level": {}}

    for i, record_data in enumerate(records):
        # Build DataRecord from input
        record_id = record_data.get("id", str(i))
        text = record_data.get("text", "")
        metadata = record_data.get("metadata", {})
        source = record_data.get("source", "api_upload")

        if not text:
            continue

        # Check if this record is a duplicate
        is_duplicate = dedup_detector and kept_record_ids and record_id not in kept_record_ids
        dedup_info = dedup_record_info.get(record_id)

        data_record = DataRecord(
            id=record_id,
            text=text,
            metadata=metadata,
            source=source,
        )

        # Process the record for PII (if enabled and not a duplicate)
        pii_entities = []
        cleaned_text = text
        pii_action = "pass"
        toxic_action = "pass"
        pii_count = 0
        # Individual detector status
        pii_status = "clean"
        toxic_status = "clean"
        dedup_status = "duplicate" if is_duplicate else "unique"

        # Only process PII/Toxicity for non-duplicates (Stage 2)
        pii_entities_raw = []  # Keep original PIIEntity objects for combined redaction
        if processor and not is_duplicate:
            processed = processor.process_record(data_record)
            cleaned_text = processed.cleaned_text
            pii_action = processed.action.value
            pii_count = processed.pii_count

            # Replace generic "anonymize" with the actual method name
            if pii_action == "anonymize":
                pii_action = config.anonymization.default_method.value

            # Set PII status
            if pii_count > 0:
                if pii_action == "flag":
                    pii_status = "flagged"
                else:
                    pii_status = "detected"

            # Extract PII entities
            pii_entities_raw = processed.detections.get("pii", [])
            for entity in pii_entities_raw:
                pii_entities.append(PIIEntitySchema(
                    text=entity.text,
                    pii_type=entity.pii_type.value,
                    start=entity.start,
                    end=entity.end,
                    confidence=entity.confidence,
                    detector=entity.detector,
                    context=entity.context,
                    validated=entity.validated,
                ))

        # Process toxicity if enabled (only for non-duplicates - Stage 2)
        # Detect on original text so PII detection does not affect toxicity results
        toxicity_result = None
        pii_cleaned_text = cleaned_text  # Text with only PII anonymization
        toxic_cleaned_text = text  # Text with only toxicity anonymization (from original)
        final_cleaned_text = cleaned_text  # Combined: both applied
        if toxicity_detector and not is_duplicate:
            tox_process_result = toxicity_detector.process(text)
            toxic_spans = tox_process_result.spans
            stages_run = list(tox_process_result.cascade_stages_run)
            if toxic_spans:
                toxicity_stats["records_with_toxicity"] += 1
                max_confidence = max(s.confidence for s in toxic_spans)
                # Determine level based on confidence
                if max_confidence >= 0.9:
                    level = "SEVERE"
                elif max_confidence >= 0.7:
                    level = "HIGH"
                elif max_confidence >= 0.5:
                    level = "MEDIUM"
                else:
                    level = "LOW"

                toxicity_stats["toxicity_by_level"][level] = toxicity_stats["toxicity_by_level"].get(level, 0) + 1

                # Sanitize toxic content using toxicity-specific method
                toxic_status = "detected"
                anon_method = config.toxicity.anonymization_method.value
                # Mask not supported for nuanced/hatebert (whole-text spans)
                preset_val = config.toxicity.preset.value
                if anon_method == "mask" and preset_val in ("nuanced", "hatebert"):
                    anon_method = "redact"
                if level in ("HIGH", "SEVERE"):
                    if anon_method == "remove":
                        toxic_action = "remove"
                    else:
                        # Apply toxicity anonymization independently
                        toxic_cleaned_text = anonymize_toxic_spans(text, toxic_spans, anon_method)
                        # Combined: apply both PII and toxic spans to original text
                        final_cleaned_text = combine_pii_and_toxic_redactions(
                            text, pii_entities_raw, processor, toxic_spans, anon_method
                        )
                        toxic_action = anon_method  # redact or mask

                toxicity_result = ToxicityResultSchema(
                    is_toxic=True,
                    level=level,
                    confidence=max_confidence,
                    spans=[ToxicSpanSchema(
                        text=s.text,
                        toxicity_type=s.toxicity_type.value if hasattr(s.toxicity_type, 'value') else str(s.toxicity_type),
                        start=s.start,
                        end=s.end,
                        confidence=s.confidence,
                        level=s.level.value if hasattr(s.level, 'value') else str(s.level),
                        category=s.category,
                    ) for s in toxic_spans],
                    stages_run=stages_run,
                )
            else:
                toxicity_result = ToxicityResultSchema(
                    is_toxic=False,
                    level="NONE",
                    confidence=0.0,
                    spans=[],
                    stages_run=stages_run,
                )

        # Build deduplication result for this record
        dedup_result_schema = None
        if dedup_info:
            dedup_result_schema = DeduplicationRecordResultSchema(
                is_duplicate=dedup_info["is_duplicate"],
                duplicate_of=dedup_info.get("duplicate_of"),
            )

        # Compute overall action (most restrictive wins: remove > anonymize > flag > pass)
        if is_duplicate:
            action = "remove"
        else:
            ACTION_PRIORITY = {"remove": 3, "redact": 2, "hash": 2, "mask": 2, "anonymize": 2, "flag": 1, "pass": 0}
            action = max([pii_action, toxic_action], key=lambda a: ACTION_PRIORITY.get(a, 0))

        record_result = RecordResult(
            id=record_id,
            original_text=data_record.text,
            action=action,
            dedup_status=dedup_status,
            deduplication=dedup_result_schema,
        )

        # Dedup fields - always included when dedup info is available
        if dedup_info:
            record_result.occurrence_count = dedup_info.get("occurrence_count", 1)
            record_result.similarity_score = dedup_info.get("similarity_score")

        # Stage 2 fields - only populated for non-duplicate records when stage 2 is active
        if not is_duplicate and (processor or toxicity_detector):
            record_result.cleaned_text = final_cleaned_text
            record_result.pii_cleaned_text = pii_cleaned_text
            record_result.toxic_cleaned_text = toxic_cleaned_text
            record_result.pii_action = pii_action
            record_result.toxic_action = toxic_action
            record_result.pii_status = pii_status
            record_result.toxic_status = toxic_status
            record_result.pii_entities = pii_entities
            record_result.pii_count = pii_count
            record_result.toxicity = toxicity_result
            if dedup_info:
                record_result.duplicate_group_id = dedup_info.get("duplicate_group_id")

        results.append(record_result)

    # Get statistics
    if processor:
        stats = processor.get_stats()
    else:
        # Default stats when PII processing is disabled
        stats = {
            "records_processed": len(records),
            "records_clean": len(records),
            "records_anonymized": 0,
            "records_removed": 0,
            "records_flagged": 0,
            "records_error": 0,
            "pii_detected": 0,
            "pii_by_type": {},
        }

    return ProcessingResponse(
        success=True,
        message=f"Processed {len(results)} records",
        stats=ProcessingStats(
            records_processed=stats["records_processed"],
            records_clean=stats["records_clean"],
            records_anonymized=stats["records_anonymized"],
            records_removed=stats["records_removed"],
            records_flagged=stats["records_flagged"],
            records_error=stats["records_error"],
            pii_detected=stats["pii_detected"],
            pii_by_type=stats["pii_by_type"],
            records_with_toxicity=toxicity_stats["records_with_toxicity"],
            toxicity_by_level=toxicity_stats["toxicity_by_level"],
            records_deduplicated=dedup_stats["records_deduplicated"],
            duplicate_groups=dedup_stats["duplicate_groups"],
            dedup_method=dedup_stats["dedup_method"],
        ),
        results=results,
        config_used={
            "detector_type": config.detector_type.value,
            "preset": config.preset,
            "min_confidence": config.min_confidence,
            "anonymization_method": config.anonymization.default_method.value,
            "anonymization_enabled": config.anonymization.enabled,
            "pii_enabled": config.pii_enabled,
            "toxicity": {
                "enabled": config.toxicity.enabled,
                "preset": config.toxicity.preset.value if config.toxicity.enabled else None,
                "anonymization_method": config.toxicity.anonymization_method.value if config.toxicity.enabled else None,
            },
            "deduplication": {
                "enabled": config.deduplication.enabled,
                "dedup_type": dedup_stats["dedup_method"],
            },
        },
        duplicate_groups=duplicate_groups_list,
    )


@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint with detector status."""
    detectors = [
        {"name": name, "available": avail, "status": msg}
        for name, (avail, msg) in _detector_status.items()
    ]
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        detectors=detectors
    )


@app.get("/config/options", response_model=ConfigPresetsResponse)
async def get_config_options():
    """Get available configuration options."""
    return ConfigPresetsResponse(
        presets=["gdpr", "ccpa", "hipaa", "high_recall", "high_precision", "cascade", "cascade_fast"],
        pii_types=[t.value for t in PIITypeEnum],
        detector_types=[d.value for d in DetectorTypeEnum],
        anonymization_methods=[m.value for m in AnonymizationMethodEnum],
        toxicity_presets=[t.value for t in ToxicityPresetEnum],
    )


@app.get("/detectors/status")
async def get_detector_status():
    """Get PII detector availability status."""
    from utils.detector_check import check_all_detectors

    status = check_all_detectors()
    detectors = []

    for name, (available, message) in status.items():
        detectors.append({
            "name": name,
            "available": available,
            "status": message,
        })

    all_available = all(d["available"] for d in detectors)

    install_instructions = {}
    if not status["spacy"][0]:
        install_instructions["spacy"] = [
            "pip install spacy",
            "python -m spacy download en_core_web_trf"
        ]
    if not status["ab_ai"][0]:
        install_instructions["ab_ai"] = [
            "pip install transformers torch huggingface-hub"
        ]

    return {
        "all_available": all_available,
        "detectors": detectors,
        "install_instructions": install_instructions if install_instructions else None,
    }


@app.post("/detectors/install")
async def install_detectors(detector: str = None):
    """Install missing PII detectors. `detector` may be 'spacy', 'ab_ai', or None for all."""
    from utils.detector_check import install_spacy, install_transformers, check_all_detectors

    results = {}

    if detector is None or detector == "spacy":
        status = check_all_detectors()
        if not status["spacy"][0]:
            success = install_spacy()
            results["spacy"] = "installed" if success else "failed"
        else:
            results["spacy"] = "already_installed"

    if detector is None or detector == "ab_ai":
        status = check_all_detectors()
        if not status["ab_ai"][0]:
            success = install_transformers()
            results["ab_ai"] = "installed" if success else "failed"
        else:
            results["ab_ai"] = "already_installed"

    # Refresh global status
    global _detector_status
    _detector_status = check_all_detectors()

    return {
        "results": results,
        "current_status": {
            name: {"available": avail, "status": msg}
            for name, (avail, msg) in _detector_status.items()
        }
    }


def parse_jsonl_content(content_str: str) -> List[Dict[str, Any]]:
    """Parse JSONL content string into a list of records."""
    records = []
    for line_num, line in enumerate(content_str.strip().split("\n"), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
            if "text" not in record:
                record["text"] = record.get("content", "") or record.get("comment_text", "")
            if not record.get("text", "").strip():
                logger.warning(f"Skipping record on line {line_num}: empty text field")
                continue
            if not record.get("id"):
                record["id"] = str(line_num)
            records.append(record)
        except json.JSONDecodeError as e:
            logger.warning(f"Skipping invalid JSON on line {line_num}: {e}")
            continue
    return records


def _log_event(level: str, message: str, **kwargs) -> str:
    """Helper to build a log SSE event."""
    data = {"type": "log", "level": level, "message": message}
    data.update(kwargs)
    return f"data: {json.dumps(data)}\n\n"


def process_records_streaming(records: List[Dict[str, Any]], config: PIIConfigRequest):
    """Generator that yields progress updates and final result."""
    total = len(records)

    # Attach a log capture handler to forward backend logger messages to SSE
    log_capture = _SSELogCapture()
    # Capture from root logger of our package so all sub-modules are included
    root_pkg_logger = logging.getLogger("validation")
    utils_logger = logging.getLogger("utils")
    root_pkg_logger.addHandler(log_capture)
    utils_logger.addHandler(log_capture)

    def _flush_captured():
        """Yield any logs captured from backend loggers."""
        return log_capture.flush_events()

    try:
        yield from _process_records_inner(records, config, total, _flush_captured)
    finally:
        root_pkg_logger.removeHandler(log_capture)
        utils_logger.removeHandler(log_capture)


def _process_records_inner(records, config, total, _flush_captured):
    yield _log_event("info", f"Starting pipeline with {total} records")

    # --- Check detector availability ---
    detector_status = check_all_detectors()
    for det_name, (available, status_msg) in detector_status.items():
        if available:
            yield _log_event("success", f"Detector '{det_name}' available: {status_msg}")
        else:
            yield _log_event("warn", f"Detector '{det_name}' not available: {status_msg}")
            if det_name == "spacy":
                yield _log_event("warn", "Install spaCy: pip install spacy && python -m spacy download en_core_web_trf")
            elif det_name == "ab_ai":
                yield _log_event("warn", "Install transformers: pip install transformers torch huggingface-hub")

    # Initialize deduplication detector if enabled
    dedup_detector = None
    dedup_stats = {"records_deduplicated": 0, "duplicate_groups": 0, "dedup_method": None}
    kept_record_ids = set()
    dedup_record_info: Dict[str, Dict[str, Any]] = {}  # record_id -> dedup info
    duplicate_groups_list: List[Dict[str, Any]] = []
    record_texts: Dict[str, str] = {}  # record_id -> text for group display

    if config.deduplication.enabled:
        dedup_type = getattr(config.deduplication, 'dedup_type', None)
        dedup_method_name = dedup_type.value if dedup_type else "exact"
        yield _log_event("info", f"Initializing deduplication detector ({dedup_method_name})...")
        try:
            dedup_detector = build_deduplication_detector(config)
            dedup_stats["dedup_method"] = dedup_method_name
            yield _log_event("success", f"Deduplication detector ({dedup_method_name}) initialized")

            # Process all records for deduplication first
            yield _log_event("info", f"Running batch deduplication on {total} records...")
            dedup_records = [(r.get("id", str(i)), r.get("text", "")) for i, r in enumerate(records)]
            for record_id, text in dedup_records:
                record_texts[record_id] = text

            dedup_result = dedup_detector.process_batch(dedup_records)

            kept_record_ids = set(dedup_result.kept_ids)
            dedup_stats["records_deduplicated"] = len(dedup_result.removed_ids)

            # Build deduplication info for each record
            for dup_record in dedup_result.result.duplicates:
                dedup_record_info[dup_record.record_id] = {
                    "is_duplicate": dup_record.is_duplicate,
                    "duplicate_of": dup_record.original_id,
                    "duplicate_group_id": dup_record.content_hash,
                    "occurrence_count": dup_record.occurrence_count,
                    "similarity_score": getattr(dup_record, 'similarity_score', None),
                }

            # Build duplicate groups for UI (only groups with duplicates)
            for hash_val, ids in dedup_result.hash_to_ids.items():
                if len(ids) > 1:
                    original_id = ids[0]
                    duplicate_ids = ids[1:]
                    duplicate_groups_list.append({
                        "group_id": hash_val[:16] if hash_val else str(len(duplicate_groups_list)),
                        "original_id": original_id,
                        "original_text": record_texts.get(original_id, "")[:500],
                        "duplicate_ids": duplicate_ids,
                        "count": len(ids),
                    })

            dedup_stats["duplicate_groups"] = len(duplicate_groups_list)
            yield _log_event("success",
                f"Deduplication complete: {dedup_stats['records_deduplicated']} duplicates found "
                f"in {dedup_stats['duplicate_groups']} groups, {len(kept_record_ids)} unique records kept")
        except ImportError as e:
            yield _log_event("error", f"Deduplication detector requires missing library: {e}")
            if "datasketch" in str(e):
                yield _log_event("warn", "Install MinHash support: pip install datasketch")
            elif "sentence_transformers" in str(e) or "torch" in str(e):
                yield _log_event("warn", "Install semantic dedup: pip install sentence-transformers torch")
            logger.warning(f"Failed to initialize deduplication detector: {e}")
        except Exception as e:
            yield _log_event("error", f"Failed to initialize deduplication detector: {e}")
            logger.warning(f"Failed to initialize deduplication detector: {e}")
    else:
        yield _log_event("info", "Deduplication: skipped (disabled)")
    yield from _flush_captured()

    processor = None
    if config.pii_enabled:
        detector_type = config.detector_type.value
        yield _log_event("info", f"Initializing PII detector ({detector_type})...")
        pipeline_config = build_pipeline_config(config)
        try:
            processor = PIIProcessor(pipeline_config)
            yield _log_event("success", f"PII detector ({detector_type}) initialized successfully")
        except ImportError as e:
            yield _log_event("error", f"PII detector requires missing library: {e}")
            if "spacy" in str(e).lower():
                yield _log_event("warn", "Install spaCy: pip install spacy && python -m spacy download en_core_web_trf")
            elif "transformers" in str(e).lower() or "torch" in str(e).lower():
                yield _log_event("warn", "Install transformers: pip install transformers torch huggingface-hub")
            else:
                yield _log_event("warn", f"Install missing dependency: pip install {e}")
            yield f"data: {json.dumps({'error': f'Detector requires additional dependencies: {e}'})}\n\n"
            return
        except Exception as e:
            yield _log_event("error", f"Failed to initialize PII detector: {e}")
            yield f"data: {json.dumps({'error': f'Failed to initialize detector: {e}'})}\n\n"
            return
    else:
        yield _log_event("info", "PII detection: skipped (disabled)")
    yield from _flush_captured()

    # Initialize toxicity detector if enabled
    toxicity_detector = None
    if config.toxicity.enabled:
        preset = config.toxicity.preset.value
        yield _log_event("info", f"Initializing toxicity detector (preset: {preset})...")
        try:
            device = config.toxicity.device if hasattr(config.toxicity, 'device') else "cpu"
            if preset == "nuanced":
                toxicity_config = ToxicityDetectorConfig.nuanced_preset()
                toxicity_config.detoxify.device = device
                toxicity_detector = CascadeToxicityDetector(toxicity_config)
            elif preset == "hatebert":
                toxicity_config = ToxicityDetectorConfig.hatebert_preset()
                toxicity_config.hatebert.device = device
                toxicity_detector = CascadeToxicityDetector(toxicity_config)
            elif preset == "cascade":
                toxicity_config = ToxicityDetectorConfig.nuanced_preset()
                toxicity_config.name = "cascade"
                toxicity_config.detoxify.device = device
                toxicity_config.hatebert = HateBERTConfig(enabled=True, model_name="unitary/toxic-bert", confidence_threshold=0.5, device=device)
                toxicity_config.cascade.skip_hatebert_if_detoxify_confident = False
                toxicity_detector = CascadeToxicityDetector(toxicity_config)
            else:
                toxicity_detector = LexicalToxicityDetector()
            yield _log_event("success", f"Toxicity detector ({preset}) initialized on {device}")

        except ImportError as e:
            yield _log_event("error", f"Toxicity detector requires missing library: {e}")
            if "detoxify" in str(e).lower():
                yield _log_event("warn", "Install Detoxify: pip install detoxify")
            elif "transformers" in str(e).lower() or "torch" in str(e).lower():
                yield _log_event("warn", "Install transformers: pip install transformers torch")
            else:
                yield _log_event("warn", f"Install missing dependency: pip install {e}")
            logger.warning(f"Failed to initialize toxicity detector: {e}")
        except Exception as e:
            yield _log_event("error", f"Failed to initialize toxicity detector: {e}")
            logger.warning(f"Failed to initialize toxicity detector: {e}")
    else:
        yield _log_event("info", "Toxicity detection: skipped (disabled)")
    yield from _flush_captured()

    # --- Begin per-record processing ---
    enabled_stages = []
    if dedup_detector:
        enabled_stages.append("deduplication")
    if processor:
        enabled_stages.append("PII")
    if toxicity_detector:
        enabled_stages.append("toxicity")
    yield _log_event("info", f"Processing {total} records through: {', '.join(enabled_stages) if enabled_stages else 'no active detectors'}")

    results: List[Dict[str, Any]] = []
    toxicity_stats = {"records_with_toxicity": 0, "toxicity_by_level": {}}

    for i, record_data in enumerate(records):
        # Build DataRecord from input
        record_id = record_data.get("id", str(i))
        text = record_data.get("text", "")
        metadata = record_data.get("metadata", {})
        source = record_data.get("source", "api_upload")

        if not text:
            # Still count as processed for progress
            yield f"data: {json.dumps({'type': 'progress', 'processed': i + 1, 'total': total})}\n\n"
            continue

        # Check if this record is a duplicate (don't skip - include in results)
        is_duplicate = dedup_detector and kept_record_ids and record_id not in kept_record_ids
        dedup_info = dedup_record_info.get(record_id)

        data_record = DataRecord(
            id=record_id,
            text=text,
            metadata=metadata,
            source=source,
        )

        # Process the record for PII (if enabled and not a duplicate - Stage 2)
        pii_entities = []
        cleaned_text = text
        pii_action = "pass"
        toxic_action = "pass"
        pii_count = 0
        # Individual detector status
        pii_status = "clean"
        toxic_status = "clean"
        dedup_status = "duplicate" if is_duplicate else "unique"

        pii_entities_raw = []  # Keep original PIIEntity objects for combined redaction
        if processor and not is_duplicate:
            processed = processor.process_record(data_record)
            cleaned_text = processed.cleaned_text
            pii_action = processed.action.value
            pii_count = processed.pii_count

            # Replace generic "anonymize" with the actual method name
            if pii_action == "anonymize":
                pii_action = config.anonymization.default_method.value

            # Set PII status
            if pii_count > 0:
                if pii_action == "flag":
                    pii_status = "flagged"
                else:
                    pii_status = "detected"

            # Extract PII entities
            pii_entities_raw = processed.detections.get("pii", [])
            for entity in pii_entities_raw:
                pii_entities.append({
                    "text": entity.text,
                    "pii_type": entity.pii_type.value,
                    "start": entity.start,
                    "end": entity.end,
                    "confidence": entity.confidence,
                    "detector": entity.detector,
                    "context": entity.context,
                    "validated": entity.validated,
                })

        # Process toxicity if enabled (only for non-duplicates - Stage 2)
        # Detect on original text so PII detection does not affect toxicity results
        toxicity_result = None
        pii_cleaned_text = cleaned_text  # Text with only PII anonymization
        toxic_cleaned_text = text  # Text with only toxicity anonymization (from original)
        final_cleaned_text = cleaned_text  # Combined: both applied
        if toxicity_detector and not is_duplicate:
            tox_process_result = toxicity_detector.process(text)
            toxic_spans = tox_process_result.spans
            stages_run = list(tox_process_result.cascade_stages_run)
            if toxic_spans:
                toxicity_stats["records_with_toxicity"] += 1
                max_confidence = max(s.confidence for s in toxic_spans)
                if max_confidence >= 0.9:
                    level = "SEVERE"
                elif max_confidence >= 0.7:
                    level = "HIGH"
                elif max_confidence >= 0.5:
                    level = "MEDIUM"
                else:
                    level = "LOW"

                toxicity_stats["toxicity_by_level"][level] = toxicity_stats["toxicity_by_level"].get(level, 0) + 1

                # Set toxicity action based on level and config
                # Sanitize toxic content using toxicity-specific method
                toxic_status = "detected"
                anon_method = config.toxicity.anonymization_method.value
                # Mask not supported for nuanced/hatebert (whole-text spans)
                preset_val = config.toxicity.preset.value
                if anon_method == "mask" and preset_val in ("nuanced", "hatebert"):
                    anon_method = "redact"
                if level in ("HIGH", "SEVERE"):
                    if anon_method == "remove":
                        toxic_action = "remove"
                    else:
                        # Apply toxicity anonymization independently
                        toxic_cleaned_text = anonymize_toxic_spans(text, toxic_spans, anon_method)
                        # Combined: apply both PII and toxic spans to original text
                        final_cleaned_text = combine_pii_and_toxic_redactions(
                            text, pii_entities_raw, processor, toxic_spans, anon_method
                        )
                        toxic_action = anon_method  # redact or mask

                toxicity_result = {
                    "is_toxic": True,
                    "level": level,
                    "confidence": max_confidence,
                    "spans": [{
                        "text": s.text,
                        "toxicity_type": s.toxicity_type.value if hasattr(s.toxicity_type, 'value') else str(s.toxicity_type),
                        "start": s.start,
                        "end": s.end,
                        "confidence": s.confidence,
                        "level": s.level.value if hasattr(s.level, 'value') else str(s.level),
                        "category": s.category,
                    } for s in toxic_spans],
                    "stages_run": stages_run,
                }
            else:
                toxicity_result = {
                    "is_toxic": False,
                    "level": "NONE",
                    "confidence": 0.0,
                    "spans": [],
                    "stages_run": stages_run,
                }

        # Build deduplication result for this record
        dedup_result_dict = None
        if dedup_info:
            dedup_result_dict = {
                "is_duplicate": dedup_info["is_duplicate"],
                "duplicate_of": dedup_info.get("duplicate_of"),
            }

        # Compute overall action (most restrictive wins: remove > anonymize > flag > pass)
        if is_duplicate:
            action = "remove"
        else:
            ACTION_PRIORITY = {"remove": 3, "redact": 2, "hash": 2, "mask": 2, "anonymize": 2, "flag": 1, "pass": 0}
            action = max([pii_action, toxic_action], key=lambda a: ACTION_PRIORITY.get(a, 0))

        record_result = {
            "id": record_id,
            "original_text": record_data["text"],
            "action": action,
            "dedup_status": dedup_status,
        }

        if dedup_result_dict:
            record_result["deduplication"] = dedup_result_dict

        # Dedup fields - always included when dedup info is available
        if dedup_info:
            record_result["occurrence_count"] = dedup_info.get("occurrence_count", 1)
            record_result["similarity_score"] = dedup_info.get("similarity_score")

        # Stage 2 fields - only populated for non-duplicate records when stage 2 is active
        if not is_duplicate and (processor or toxicity_detector):
            record_result["cleaned_text"] = final_cleaned_text
            record_result["pii_cleaned_text"] = pii_cleaned_text
            record_result["toxic_cleaned_text"] = toxic_cleaned_text
            record_result["pii_action"] = pii_action
            record_result["toxic_action"] = toxic_action
            record_result["pii_status"] = pii_status
            record_result["toxic_status"] = toxic_status
            record_result["pii_entities"] = pii_entities
            record_result["pii_count"] = pii_count
            record_result["toxicity"] = toxicity_result
            if dedup_info:
                record_result["duplicate_group_id"] = dedup_info.get("duplicate_group_id")

        results.append(record_result)

        # Yield progress update + any captured backend logs
        yield from _flush_captured()
        yield f"data: {json.dumps({'type': 'progress', 'processed': i + 1, 'total': total})}\n\n"

    # --- Summary log ---
    yield _log_event("success", f"Processing complete: {len(results)} records processed")

    # Get statistics and yield final result
    if processor:
        stats = processor.get_stats()
    else:
        # Default stats when PII processing is disabled
        stats = {
            "records_processed": len(records),
            "records_clean": len(records),
            "records_anonymized": 0,
            "records_removed": 0,
            "records_flagged": 0,
            "records_error": 0,
            "pii_detected": 0,
            "pii_by_type": {},
        }

    final_response = {
        "type": "complete",
        "success": True,
        "message": f"Processed {len(results)} records",
        "stats": {
            "records_processed": stats["records_processed"],
            "records_clean": stats["records_clean"],
            "records_anonymized": stats["records_anonymized"],
            "records_removed": stats["records_removed"],
            "records_flagged": stats["records_flagged"],
            "records_error": stats["records_error"],
            "pii_detected": stats["pii_detected"],
            "pii_by_type": stats["pii_by_type"],
            "records_with_toxicity": toxicity_stats["records_with_toxicity"],
            "toxicity_by_level": toxicity_stats["toxicity_by_level"],
            "records_deduplicated": dedup_stats["records_deduplicated"],
            "duplicate_groups": dedup_stats["duplicate_groups"],
            "dedup_method": dedup_stats["dedup_method"],
        },
        "results": results,
        "config_used": {
            "detector_type": config.detector_type.value,
            "preset": config.preset,
            "min_confidence": config.min_confidence,
            "anonymization_method": config.anonymization.default_method.value,
            "anonymization_enabled": config.anonymization.enabled,
            "pii_enabled": config.pii_enabled,
            "toxicity": {
                "enabled": config.toxicity.enabled,
                "preset": config.toxicity.preset.value if config.toxicity.enabled else None,
                "anonymization_method": config.toxicity.anonymization_method.value if config.toxicity.enabled else None,
            },
            "deduplication": {
                "enabled": config.deduplication.enabled,
                "dedup_type": dedup_stats["dedup_method"],
            },
        },
        "duplicate_groups": duplicate_groups_list,
    }

    yield f"data: {json.dumps(final_response)}\n\n"


@app.post("/process/jsonl/stream")
async def process_jsonl_file_stream(
    file: UploadFile = File(...),
    config: str = Form(default=None),
):
    """Process a JSONL file with SSE streaming progress updates."""
    if not file.filename.endswith((".jsonl", ".json")):
        raise HTTPException(status_code=400, detail="File must be .jsonl or .json format")

    # Parse config
    pii_config = PIIConfigRequest()
    if config:
        try:
            config_dict = json.loads(config)
            pii_config = PIIConfigRequest(**config_dict)
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid config JSON: {e}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid config: {e}")

    # Read and parse JSONL file
    try:
        content = await file.read()
        content_str = content.decode("utf-8")
        records = parse_jsonl_content(content_str)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {e}")

    if not records:
        raise HTTPException(status_code=400, detail="No valid records found in file")

    return StreamingResponse(
        process_records_streaming(records, pii_config),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        }
    )


@app.post("/process/jsonl", response_model=ProcessingResponse)
async def process_jsonl_file(
    file: UploadFile = File(...),
    config: str = Form(default=None),  # JSON string of PIIConfigRequest
):
    """Process a JSONL file through the PII detection pipeline.

    Each line should be a JSON object with at least a "text" field.
    Optional fields: "id", "metadata", "source".
    """
    if not file.filename.endswith((".jsonl", ".json")):
        raise HTTPException(status_code=400, detail="File must be .jsonl or .json format")

    # Parse config
    pii_config = PIIConfigRequest()
    if config:
        try:
            config_dict = json.loads(config)
            pii_config = PIIConfigRequest(**config_dict)
            logger.info(f"Config received - preset: {pii_config.preset}, anonymization_method: {pii_config.anonymization.default_method.value}")
        except json.JSONDecodeError as e:
            raise HTTPException(status_code=400, detail=f"Invalid config JSON: {e}")
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid config: {e}")
    else:
        logger.warning("No config provided in request, using defaults (REDACT)")

    # Read and parse JSONL file
    try:
        content = await file.read()
        content_str = content.decode("utf-8")
        records = parse_jsonl_content(content_str)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error reading file: {e}")

    if not records:
        raise HTTPException(status_code=400, detail="No valid records found in file")

    # Process records
    try:
        response = process_records(records, pii_config)
        return response
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")


@app.post("/process/text", response_model=ProcessingResponse)
async def process_text(
    text: str,
    config: PIIConfigRequest = None,
):
    """Process a single text string through the PII detection pipeline."""
    if not config:
        config = PIIConfigRequest()

    records = [{"id": "1", "text": text}]

    try:
        response = process_records(records, config)
        return response
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")


@app.post("/process/batch", response_model=ProcessingResponse)
async def process_batch(
    records: List[Dict[str, Any]],
    config: PIIConfigRequest = None,
):
    """Process a batch of records through the PII detection pipeline."""
    if not config:
        config = PIIConfigRequest()

    try:
        response = process_records(records, config)
        return response
    except Exception as e:
        logger.error(f"Processing error: {e}")
        raise HTTPException(status_code=500, detail=f"Processing error: {e}")


@app.post("/download/results")
async def download_results(results: List[RecordResult], format: str = "jsonl"):
    """Download processing results as a file."""
    if format not in ("jsonl", "json"):
        raise HTTPException(status_code=400, detail="Format must be 'jsonl' or 'json'")

    # Create temporary file
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=f".{format}",
        delete=False
    ) as f:
        if format == "jsonl":
            for result in results:
                f.write(json.dumps(result.model_dump()) + "\n")
        else:
            f.write(json.dumps([r.model_dump() for r in results], indent=2))

        temp_path = f.name

    return FileResponse(
        temp_path,
        media_type="application/json",
        filename=f"pii_results.{format}",
    )


# Run with: uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
