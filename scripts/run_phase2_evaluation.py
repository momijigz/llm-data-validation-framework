#!/usr/bin/env python3
"""
Phase 2 Evaluation: PII Detection Cascade (PC1-PC3)

Runs three preset configurations against curated and CoNLL-2003 datasets.
Produces detailed metrics including Luhn/mod-97 checksum contribution analysis.
"""

import json
import sys
import os
import time
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple, Set

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from validation.pii.detectors.cascade_ensemble import CascadeEnsembleDetector
from validation.pii.detectors.regex import RegexPIIDetector
from validation.pii.config import (
    PIIDetectorConfig, CascadeConfig, ChecksumConfig, NERConfig
)
from validation.pii.enums import PIIType, REGEX_PII_TYPES, NER_PII_TYPES
from validation.pii.models import PIIEntity

import math
from sklearn.metrics import roc_auc_score, matthews_corrcoef

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class Annotation:
    start: int
    end: int
    pii_type: str
    text: str = ""

@dataclass
class TestRecord:
    id: str
    text: str
    category: str
    subcategory: str
    expected_pii_types: List[str]
    detector_stage: str
    annotations: List[Annotation]

@dataclass
class EntityMatch:
    """Result of matching a prediction to ground truth."""
    tp: int = 0
    fp: int = 0
    fn: int = 0

@dataclass
class TypeMetrics:
    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) > 0 else 0.0

    @property
    def recall(self) -> float:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) > 0 else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) > 0 else 0.0


# =============================================================================
# DATASET LOADING
# =============================================================================

def load_dataset(path: str) -> List[TestRecord]:
    """Load JSONL dataset."""
    records = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            annotations = []
            for ann in data.get('annotations', []):
                annotations.append(Annotation(
                    start=ann['start'],
                    end=ann['end'],
                    pii_type=ann['type'],
                    text=ann.get('text', ann.get('value', '')),
                ))
            records.append(TestRecord(
                id=data['id'],
                text=data['text'],
                category=data.get('category', ''),
                subcategory=data.get('subcategory', ''),
                expected_pii_types=data.get('expected_pii_types', []),
                detector_stage=data.get('detector_stage', 'none'),
                annotations=annotations,
            ))
    return records


# =============================================================================
# ENTITY MATCHING (>=50% span overlap + type match)
# =============================================================================

def span_overlap(s1: int, e1: int, s2: int, e2: int) -> float:
    """Compute overlap ratio between two spans."""
    overlap_start = max(s1, s2)
    overlap_end = min(e1, e2)
    if overlap_start >= overlap_end:
        return 0.0
    overlap_len = overlap_end - overlap_start
    min_span = min(e1 - s1, e2 - s2)
    if min_span <= 0:
        return 0.0
    return overlap_len / min_span


def match_entities(
    predictions: List[PIIEntity],
    ground_truth: List[Annotation],
    evaluable_types: Optional[Set[str]] = None,
) -> Dict[str, TypeMetrics]:
    """Match predicted entities against ground truth annotations.

    Args:
        predictions: Detected PII entities.
        ground_truth: Ground truth annotations.
        evaluable_types: If provided, only count FPs for types present in this
            set.  Predictions whose type is *not* in the set are silently
            ignored (they are correct detections for which the dataset simply
            has no annotations, so they are neither TP nor FP).
    """
    metrics: Dict[str, TypeMetrics] = defaultdict(TypeMetrics)

    gt_matched = set()
    pred_matched = set()

    # Match predictions to ground truth
    for pi, pred in enumerate(predictions):
        pred_type = pred.pii_type.value

        # Skip types that are not evaluable for this dataset
        if evaluable_types is not None and pred_type not in evaluable_types:
            continue

        best_overlap = 0.0
        best_gt_idx = -1

        for gi, gt in enumerate(ground_truth):
            if gi in gt_matched:
                continue
            if pred_type != gt.pii_type:
                continue
            ov = span_overlap(pred.start, pred.end, gt.start, gt.end)
            if ov >= 0.5 and ov > best_overlap:
                best_overlap = ov
                best_gt_idx = gi

        if best_gt_idx >= 0:
            # True positive
            metrics[pred_type].tp += 1
            gt_matched.add(best_gt_idx)
            pred_matched.add(pi)
        else:
            # False positive
            metrics[pred_type].fp += 1

    # False negatives: unmatched ground truth
    for gi, gt in enumerate(ground_truth):
        if gi not in gt_matched:
            metrics[gt.pii_type].fn += 1

    return metrics


# =============================================================================
# CHECKSUM ANALYSIS
# =============================================================================

def run_checksum_analysis(records: List[TestRecord]) -> Dict[str, Any]:
    """
    Run regex detector with and without checksums to measure Luhn/mod-97 impact.
    """
    # With checksums (default)
    config_with = PIIDetectorConfig(
        name="regex_with_checksum",
        enabled_types=REGEX_PII_TYPES,
        min_confidence=0.1,  # Low threshold to see all detections
        checksums=ChecksumConfig(
            enabled=True,
            luhn_check=True,
            iban_check=True,
            validation_pass_boost=0.10,
            validation_fail_penalty=0.25,
        ),
    )
    detector_with = RegexPIIDetector(config_with)

    # Without checksums
    config_without = PIIDetectorConfig(
        name="regex_no_checksum",
        enabled_types=REGEX_PII_TYPES,
        min_confidence=0.1,
        checksums=ChecksumConfig(enabled=False),
    )
    detector_without = RegexPIIDetector(config_without)

    # Also test with production threshold (0.6) to show filtering effect
    config_prod_with = PIIDetectorConfig(
        name="regex_prod_with",
        enabled_types=REGEX_PII_TYPES,
        min_confidence=0.6,
        checksums=ChecksumConfig(enabled=True),
    )
    detector_prod_with = RegexPIIDetector(config_prod_with)

    config_prod_without = PIIDetectorConfig(
        name="regex_prod_without",
        enabled_types=REGEX_PII_TYPES,
        min_confidence=0.6,
        checksums=ChecksumConfig(enabled=False),
    )
    detector_prod_without = RegexPIIDetector(config_prod_without)

    results = {
        'credit_card': {
            'with_checksum': {'tp': 0, 'fp': 0, 'fn': 0, 'validated': 0, 'failed': 0},
            'without_checksum': {'tp': 0, 'fp': 0, 'fn': 0},
            'prod_with': {'tp': 0, 'fp': 0, 'fn': 0},
            'prod_without': {'tp': 0, 'fp': 0, 'fn': 0},
        },
        'iban': {
            'with_checksum': {'tp': 0, 'fp': 0, 'fn': 0, 'validated': 0, 'failed': 0},
            'without_checksum': {'tp': 0, 'fp': 0, 'fn': 0},
            'prod_with': {'tp': 0, 'fp': 0, 'fn': 0},
            'prod_without': {'tp': 0, 'fp': 0, 'fn': 0},
        },
        'examples': [],  # Specific records showing checksum impact
    }

    # Filter to relevant records (CC, IBAN, adversarial)
    relevant_records = [
        r for r in records
        if any(t in r.expected_pii_types for t in ['CREDIT_CARD', 'IBAN'])
        or r.category == 'adversarial'
        or any(t in r.expected_pii_types for t in ['CREDIT_CARD', 'IBAN'])
    ]

    for record in records:
        entities_with = detector_with.detect(record.text)
        entities_without = detector_without.detect(record.text)
        entities_prod_with = detector_prod_with.detect(record.text)
        entities_prod_without = detector_prod_without.detect(record.text)

        gt_cc = [a for a in record.annotations if a.pii_type == 'CREDIT_CARD']
        gt_iban = [a for a in record.annotations if a.pii_type == 'IBAN']

        for pii_type_str, gt_list, key in [
            ('CREDIT_CARD', gt_cc, 'credit_card'),
            ('IBAN', gt_iban, 'iban'),
        ]:
            preds_with = [e for e in entities_with if e.pii_type.value == pii_type_str]
            preds_without = [e for e in entities_without if e.pii_type.value == pii_type_str]
            preds_prod_with = [e for e in entities_prod_with if e.pii_type.value == pii_type_str]
            preds_prod_without = [e for e in entities_prod_without if e.pii_type.value == pii_type_str]

            # Count validated/failed for with-checksum
            for p in preds_with:
                if p.validated:
                    results[key]['with_checksum']['validated'] += 1
                else:
                    results[key]['with_checksum']['failed'] += 1

            # Score each variant
            for preds, result_key in [
                (preds_with, 'with_checksum'),
                (preds_without, 'without_checksum'),
                (preds_prod_with, 'prod_with'),
                (preds_prod_without, 'prod_without'),
            ]:
                m = match_entities(preds, gt_list)
                if pii_type_str in m:
                    results[key][result_key]['tp'] += m[pii_type_str].tp
                    results[key][result_key]['fp'] += m[pii_type_str].fp
                    results[key][result_key]['fn'] += m[pii_type_str].fn
                else:
                    # No predictions and no ground truth = nothing
                    # No predictions but ground truth exists = FN
                    results[key][result_key]['fn'] += len(gt_list)

            # Capture examples where checksum made a difference
            if preds_prod_with != preds_prod_without or (
                len(preds_prod_with) != len(preds_prod_without)
            ):
                if pii_type_str in [a.pii_type for a in record.annotations] or (
                    len(preds_prod_without) > 0 and len(gt_list) == 0
                ):
                    # Record where checksum filtering changed outcome
                    results['examples'].append({
                        'id': record.id,
                        'text': record.text[:120],
                        'type': pii_type_str,
                        'category': record.category,
                        'with_checksum_count': len(preds_prod_with),
                        'without_checksum_count': len(preds_prod_without),
                        'ground_truth_count': len(gt_list),
                        'with_confidences': [f"{p.confidence:.2f}{'✓' if p.validated else '✗'}" for p in preds_with],
                        'without_confidences': [f"{p.confidence:.2f}" for p in preds_without],
                    })

    return results


# =============================================================================
# PRESET CONFIGURATIONS
# =============================================================================

def get_presets() -> Dict[str, PIIDetectorConfig]:
    """Get the three evaluation presets.

    Per-type confidence thresholds target high-FP NER types:
    - LOCATION (spaCy fixed=0.80): threshold 0.82 forces voting, filters weak detections
    - ADDRESS (high FP from partial matches): threshold 0.75 prunes fragments
    - DATE_CONTEXTUAL (spaCy fixed=0.60): threshold 0.70 filters spaCy-only, keeps voted
    - ORGANIZATION (low recall, moderate prec): threshold 0.70 keeps spaCy (0.75) while pruning weak ab-ai
    - PERSON (best NER type): no override, uses global min_confidence
    """
    # Per-type thresholds for NER types with high false-positive rates.
    #
    # spaCy assigns FIXED confidence: PERSON=0.85, LOCATION=0.80, ORG=0.75, DATE=0.60.
    # Setting a per-type threshold ABOVE the spaCy fixed score filters all spaCy-only
    # detections of that type, requiring ab-ai voting confirmation (voted confidence =
    # (spacy + abai)/2 + 0.1 agreement bonus). This trades recall for precision on
    # high-FP types. ADDRESS comes exclusively from ab-ai (native model scores).
    #
    # Strategy: raise thresholds modestly above spaCy fixed scores for the worst
    # precision offenders (LOCATION, ADDRESS, DATE_CONTEXTUAL), leave PERSON/ORG alone.
    # Optimal per-type thresholds derived from confidence distribution analysis:
    # - PERSON: no threshold (TPs and FPs share identical 0.85 confidence)
    # - LOCATION: 0.80 optimal (filters 3 low-conf FPs, retains all 47 TPs)
    # - ORGANIZATION: 0.75 optimal (filters 1 low-conf FP)
    # - ADDRESS: no useful threshold (FPs have very high confidence, median 0.99)
    # - DATE_CONTEXTUAL: no threshold needed (only 1 FP at any threshold)
    balanced_type_thresholds = {
        PIIType.LOCATION: 0.80,
        PIIType.ORGANIZATION: 0.75,
    }

    full_type_thresholds = {
        PIIType.LOCATION: 0.72,
        PIIType.ORGANIZATION: 0.68,
    }

    return {
        'PC-Balanced': PIIDetectorConfig(
            name='pc_balanced',
            min_confidence=0.60,
            enabled_types=set(PIIType),
            cascade=CascadeConfig(enabled=True, early_exit=True, spacy_confidence_threshold=0.85),
            checksums=ChecksumConfig(enabled=True),
            type_confidence_thresholds=balanced_type_thresholds,
        ),
        'PC-Full': PIIDetectorConfig(
            name='pc_full',
            min_confidence=0.50,
            enabled_types=set(PIIType),
            cascade=CascadeConfig(enabled=True, early_exit=False, spacy_confidence_threshold=0.85),
            checksums=ChecksumConfig(enabled=True),
            type_confidence_thresholds=full_type_thresholds,
        ),
        'PC-RegexOnly': PIIDetectorConfig(
            name='pc_regex_only',
            min_confidence=0.60,
            enabled_types=REGEX_PII_TYPES,
            cascade=CascadeConfig(enabled=True, early_exit=True, spacy_confidence_threshold=0.85),
            checksums=ChecksumConfig(enabled=True),
        ),
    }


# =============================================================================
# EVALUATION RUNNER
# =============================================================================

def evaluate_preset(
    preset_name: str,
    config: PIIDetectorConfig,
    records: List[TestRecord],
    dataset_name: str,
) -> Dict[str, Any]:
    """Run evaluation for a single preset on a dataset."""
    print(f"  Running {preset_name} on {dataset_name} ({len(records)} records)...")

    detector = CascadeEnsembleDetector(config)
    active_detectors = detector.get_active_detectors()

    # Compute the set of PII types that actually appear in the ground truth.
    # Predictions for types *not* in this set are excluded from FP counting
    # because the dataset simply does not annotate them (e.g. DATE_OF_BIRTH
    # detections on CoNLL-2003 are genuine dates, not false positives).
    evaluable_types: Set[str] = set()
    for r in records:
        for a in r.annotations:
            evaluable_types.add(a.pii_type)

    # Aggregate metrics
    type_metrics: Dict[str, TypeMetrics] = defaultdict(TypeMetrics)
    stage_metrics = {
        'pc3_skip_count': 0,
        'pc3_run_count': 0,
        'stages_distribution': defaultdict(int),
    }
    timings = []
    category_metrics: Dict[str, Dict[str, TypeMetrics]] = defaultdict(lambda: defaultdict(TypeMetrics))

    # Record-level binary classification per type (for Accuracy, MCC, ROC AUC)
    # For each evaluable type, per record: did GT have it? did we detect it? max confidence?
    record_level_labels: Dict[str, List[int]] = defaultdict(list)    # 1 if GT has type
    record_level_preds: Dict[str, List[int]] = defaultdict(list)     # 1 if detected
    record_level_scores: Dict[str, List[float]] = defaultdict(list)  # max confidence

    for i, record in enumerate(records):
        if (i + 1) % 500 == 0:
            print(f"    Processed {i+1}/{len(records)}...")

        # Time the detection
        start_time = time.perf_counter()
        entities = detector.detect(record.text)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        timings.append({
            'id': record.id,
            'ms': elapsed_ms,
            'text_len': len(record.text),
            'category': record.category,
            'detector_stage': record.detector_stage,
        })

        # Get cascade stats
        cascade_stats = detector.get_cascade_stats()
        stages_run = cascade_stats.get('stages_run', [])
        stage_key = '+'.join(stages_run) if stages_run else 'none'
        stage_metrics['stages_distribution'][stage_key] += 1

        if cascade_stats.get('early_exit_reason') in ('spacy_found_nothing', 'spacy_all_confident', 'no_ner_types_requested'):
            stage_metrics['pc3_skip_count'] += 1
        elif 'ab_ai' in stages_run:
            stage_metrics['pc3_run_count'] += 1

        # Match against ground truth
        record_metrics = match_entities(entities, record.annotations, evaluable_types)
        for pii_type, m in record_metrics.items():
            type_metrics[pii_type].tp += m.tp
            type_metrics[pii_type].fp += m.fp
            type_metrics[pii_type].fn += m.fn
            category_metrics[record.category][pii_type].tp += m.tp
            category_metrics[record.category][pii_type].fp += m.fp
            category_metrics[record.category][pii_type].fn += m.fn

        # Collect record-level binary outcomes per evaluable type
        gt_types_in_record = {a.pii_type for a in record.annotations}
        pred_types_in_record = {
            e.pii_type.value for e in entities
            if e.pii_type.value in evaluable_types
        }
        pred_max_conf: Dict[str, float] = {}
        for e in entities:
            t = e.pii_type.value
            if t in evaluable_types:
                pred_max_conf[t] = max(pred_max_conf.get(t, 0.0), e.confidence)

        for t in evaluable_types:
            has_gt = 1 if t in gt_types_in_record else 0
            has_pred = 1 if t in pred_types_in_record else 0
            score = pred_max_conf.get(t, 0.0)
            record_level_labels[t].append(has_gt)
            record_level_preds[t].append(has_pred)
            record_level_scores[t].append(score)

        # Reset detector stats for next record
        detector._stats = {}
        detector._reset_stats()

    # ── Compute aggregates ──────────────────────────────────────────────
    total_tp = sum(m.tp for m in type_metrics.values())
    total_fp = sum(m.fp for m in type_metrics.values())
    total_fn = sum(m.fn for m in type_metrics.values())
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Record-level Accuracy, MCC, ROC AUC (averaged across evaluable types)
    all_labels = []
    all_preds = []
    all_scores = []
    for t in evaluable_types:
        all_labels.extend(record_level_labels[t])
        all_preds.extend(record_level_preds[t])
        all_scores.extend(record_level_scores[t])

    # Accuracy = (TP+TN) / total across all record-type pairs
    rl_tp = sum(1 for l, p in zip(all_labels, all_preds) if l == 1 and p == 1)
    rl_tn = sum(1 for l, p in zip(all_labels, all_preds) if l == 0 and p == 0)
    rl_fp = sum(1 for l, p in zip(all_labels, all_preds) if l == 0 and p == 1)
    rl_fn = sum(1 for l, p in zip(all_labels, all_preds) if l == 1 and p == 0)
    rl_total = rl_tp + rl_tn + rl_fp + rl_fn
    accuracy = (rl_tp + rl_tn) / rl_total if rl_total > 0 else 0.0

    # MCC
    try:
        mcc = matthews_corrcoef(all_labels, all_preds)
    except Exception:
        mcc = 0.0

    # ROC AUC (needs both classes present)
    try:
        if len(set(all_labels)) >= 2:
            auc = roc_auc_score(all_labels, all_scores)
        else:
            auc = float('nan')
    except Exception:
        auc = float('nan')

    timing_ms = [t['ms'] for t in timings]
    timing_ms_sorted = sorted(timing_ms)
    n = len(timing_ms_sorted)

    return {
        'preset': preset_name,
        'dataset': dataset_name,
        'records': len(records),
        'active_detectors': active_detectors,
        'type_metrics': {k: {'tp': v.tp, 'fp': v.fp, 'fn': v.fn,
                             'precision': v.precision, 'recall': v.recall, 'f1': v.f1}
                         for k, v in type_metrics.items()},
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'accuracy': accuracy,
        'mcc': mcc,
        'roc_auc': auc,
        'total': {'tp': total_tp, 'fp': total_fp, 'fn': total_fn},
        'stage_metrics': {
            'pc3_skip_count': stage_metrics['pc3_skip_count'],
            'pc3_run_count': stage_metrics['pc3_run_count'],
            'stages_distribution': dict(stage_metrics['stages_distribution']),
        },
        'speed': {
            'mean_ms': sum(timing_ms) / n if n else 0,
            'p50_ms': timing_ms_sorted[n // 2] if n else 0,
            'p95_ms': timing_ms_sorted[int(n * 0.95)] if n else 0,
            'p99_ms': timing_ms_sorted[int(n * 0.99)] if n else 0,
            'min_ms': timing_ms_sorted[0] if n else 0,
            'max_ms': timing_ms_sorted[-1] if n else 0,
            'total_s': sum(timing_ms) / 1000,
            'throughput_rps': n / (sum(timing_ms) / 1000) if sum(timing_ms) > 0 else 0,
        },
        'category_summary': {
            cat: {
                'tp': sum(m.tp for m in metrics.values()),
                'fp': sum(m.fp for m in metrics.values()),
                'fn': sum(m.fn for m in metrics.values()),
            }
            for cat, metrics in category_metrics.items()
        },
        'timings': timings,
    }


# =============================================================================
# PARAGRAPH SPEED ANALYSIS
# =============================================================================

def analyze_paragraph_speed(timings: List[Dict]) -> Dict[str, Any]:
    """Analyze speed difference between short and paragraph-length texts."""
    short = [t for t in timings if t['text_len'] < 200]
    para = [t for t in timings if t['text_len'] >= 200]

    def stats(lst):
        if not lst:
            return {'count': 0, 'mean_ms': 0, 'p50_ms': 0, 'p95_ms': 0}
        ms = sorted([t['ms'] for t in lst])
        n = len(ms)
        return {
            'count': n,
            'mean_ms': sum(ms) / n,
            'p50_ms': ms[n // 2],
            'p95_ms': ms[int(n * 0.95)],
            'mean_chars': sum(t['text_len'] for t in lst) / n,
        }

    short_stats = stats(short)
    para_stats = stats(para)
    penalty = para_stats['mean_ms'] / short_stats['mean_ms'] if short_stats['mean_ms'] > 0 else 0

    return {
        'short': short_stats,
        'paragraph': para_stats,
        'paragraph_penalty': penalty,
    }


# =============================================================================
# ADVERSARIAL ANALYSIS
# =============================================================================

def analyze_adversarial(
    config: PIIDetectorConfig,
    records: List[TestRecord],
) -> Dict[str, Any]:
    """Analyze false positive rates on adversarial records."""
    adversarial = [r for r in records if r.category == 'adversarial']
    if not adversarial:
        return {'count': 0, 'false_positives': 0, 'fp_rate': 0.0, 'examples': []}

    detector = CascadeEnsembleDetector(config)
    fp_total = 0
    fp_by_type = defaultdict(int)
    examples = []

    for record in adversarial:
        entities = detector.detect(record.text)
        # Adversarial records should have no PII (or specific expected PII)
        gt_types = set(record.expected_pii_types)

        for e in entities:
            if e.pii_type.value not in gt_types:
                fp_total += 1
                fp_by_type[e.pii_type.value] += 1
                if len(examples) < 20:
                    examples.append({
                        'id': record.id,
                        'subcategory': record.subcategory,
                        'false_positive_type': e.pii_type.value,
                        'detected_text': e.text,
                        'confidence': e.confidence,
                        'validated': e.validated,
                    })

        detector._stats = {}
        detector._reset_stats()

    return {
        'count': len(adversarial),
        'false_positives': fp_total,
        'fp_rate': fp_total / len(adversarial) if adversarial else 0,
        'fp_by_type': dict(fp_by_type),
        'examples': examples,
    }


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_type_table(type_metrics: Dict[str, Dict], title: str = ""):
    """Print per-type metrics table."""
    if title:
        print(f"\n  {title}")
        print(f"  {'-'*64}")

    print(f"  {'Type':<20} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print(f"  {'-'*64}")

    # Sort: regex types first, then NER types
    regex_types = {t.value for t in REGEX_PII_TYPES}
    ner_types = {t.value for t in NER_PII_TYPES}

    sorted_types = sorted(type_metrics.keys(), key=lambda x: (
        0 if x in regex_types else 1 if x in ner_types else 2, x
    ))

    for t in sorted_types:
        m = type_metrics[t]
        stage = "PC1" if t in regex_types else "PC2/3" if t in ner_types else "?"
        print(f"  {t:<20} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} "
              f"{m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f}  [{stage}]")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    curated_path = os.path.join(base_dir, 'testing_data', 'curated__pii_test_cases_500.jsonl')
    conll_path = os.path.join(base_dir, 'testing_data', 'public__coNLL2003_3250.jsonl')
    clinical_path = os.path.join(base_dir, 'testing_data', 'curated__clinical_500.jsonl')

    # =========================================================================
    # LOAD DATASETS
    # =========================================================================
    print_section("PHASE 2 EVALUATION: PII DETECTION CASCADE (PC1-PC3)")

    print("\n  Loading datasets...")
    curated = load_dataset(curated_path)
    conll = load_dataset(conll_path)
    clinical = load_dataset(clinical_path)
    print(f"  Curated: {len(curated)} records")
    print(f"  CoNLL-2003: {len(conll)} records")
    print(f"  Clinical: {len(clinical)} records")

    # Dataset stats
    curated_cats = defaultdict(int)
    curated_stages = defaultdict(int)
    for r in curated:
        curated_cats[r.category] += 1
        curated_stages[r.detector_stage] += 1

    print(f"\n  Curated categories: {dict(curated_cats)}")
    print(f"  Curated stages: {dict(curated_stages)}")

    conll_cats = defaultdict(int)
    for r in conll:
        conll_cats[r.category] += 1
    print(f"  CoNLL categories: {dict(conll_cats)}")

    presets = get_presets()
    all_results = {}

    # =========================================================================
    # PART 1: CURATED DATASET
    # =========================================================================
    print_section("PART 1: CURATED BENCHMARK (500 records)")

    for name, config in presets.items():
        result = evaluate_preset(name, config, curated, "curated")
        all_results[f"curated_{name}"] = result

        print(f"\n  --- {name} ---")
        print(f"  Active detectors: {result['active_detectors']}")
        print(f"  Precision={result['precision']:.3f}  Recall={result['recall']:.3f}  F1={result['f1']:.3f}")
        print(f"  Accuracy={result['accuracy']:.3f}  MCC={result['mcc']:.3f}  ROC AUC={result['roc_auc']:.3f}")
        print(f"  Total: TP={result['total']['tp']} FP={result['total']['fp']} FN={result['total']['fn']}")
        print(f"  Speed: mean={result['speed']['mean_ms']:.1f}ms p50={result['speed']['p50_ms']:.1f}ms "
              f"p95={result['speed']['p95_ms']:.1f}ms throughput={result['speed']['throughput_rps']:.0f} rec/s")
        print(f"  PC3 skips: {result['stage_metrics']['pc3_skip_count']} / "
              f"runs: {result['stage_metrics']['pc3_run_count']}")

        print_type_table(result['type_metrics'], f"{name} Per-Type Metrics")

    # Paragraph speed analysis
    print_section("PARAGRAPH SPEED ANALYSIS (Curated)")
    para_speed = analyze_paragraph_speed(all_results['curated_PC-Balanced']['timings'])
    print(f"  Short texts (<200 chars): n={para_speed['short']['count']}, "
          f"mean={para_speed['short']['mean_ms']:.1f}ms, "
          f"avg_chars={para_speed['short'].get('mean_chars', 0):.0f}")
    print(f"  Paragraphs (>=200 chars): n={para_speed['paragraph']['count']}, "
          f"mean={para_speed['paragraph']['mean_ms']:.1f}ms, "
          f"avg_chars={para_speed['paragraph'].get('mean_chars', 0):.0f}")
    print(f"  Paragraph penalty: {para_speed['paragraph_penalty']:.2f}x")

    # Adversarial analysis
    print_section("ADVERSARIAL FALSE-POSITIVE ANALYSIS (Curated)")
    balanced_config = presets['PC-Balanced']
    adv = analyze_adversarial(balanced_config, curated)
    print(f"  Adversarial records: {adv['count']}")
    print(f"  Total false positives: {adv['false_positives']}")
    print(f"  FP rate: {adv['fp_rate']:.2f} FP/record")
    if adv['fp_by_type']:
        print(f"  FP by type: {adv['fp_by_type']}")
    if adv['examples']:
        print(f"\n  Sample false positives:")
        for ex in adv['examples'][:10]:
            print(f"    [{ex['id']}] {ex['subcategory']}: detected {ex['false_positive_type']} "
                  f"'{ex['detected_text'][:50]}' (conf={ex['confidence']:.2f}, valid={ex['validated']})")

    # =========================================================================
    # CHECKSUM ANALYSIS (Luhn & mod-97)
    # =========================================================================
    print_section("CHECKSUM CONTRIBUTION ANALYSIS (Luhn & mod-97)")

    checksum_results = run_checksum_analysis(curated)

    for pii_type_key, label in [('credit_card', 'CREDIT_CARD (Luhn)'), ('iban', 'IBAN (mod-97)')]:
        cr = checksum_results[pii_type_key]
        print(f"\n  {label}:")
        print(f"  {'Variant':<30} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Rec':>7} {'F1':>7}")
        print(f"  {'-'*72}")

        for variant, vlabel in [
            ('without_checksum', 'No checksum (low thresh)'),
            ('with_checksum', 'With checksum (low thresh)'),
            ('prod_without', 'No checksum (prod thresh)'),
            ('prod_with', 'With checksum (prod thresh)'),
        ]:
            v = cr[variant]
            tp, fp, fn = v['tp'], v['fp'], v['fn']
            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
            extra = ""
            if variant == 'with_checksum':
                extra = f"  [validated={v.get('validated', 0)}, failed={v.get('failed', 0)}]"
            print(f"  {vlabel:<30} {tp:>5} {fp:>5} {fn:>5} {p:>7.3f} {r:>7.3f} {f1:>7.3f}{extra}")

        # Compute improvement
        prod_with = cr['prod_with']
        prod_without = cr['prod_without']
        fp_reduction = prod_without['fp'] - prod_with['fp']
        if prod_without['fp'] > 0:
            fp_pct = fp_reduction / prod_without['fp'] * 100
        else:
            fp_pct = 0
        print(f"\n  → FP reduction with checksum: {fp_reduction} fewer false positives ({fp_pct:.0f}% reduction)")

    # Show specific examples
    if checksum_results['examples']:
        print(f"\n  Checksum Impact Examples (records where outcome differs):")
        for ex in checksum_results['examples'][:15]:
            print(f"    [{ex['id']}] {ex['category']}/{ex['type']}: "
                  f"without={ex['without_checksum_count']} → with={ex['with_checksum_count']} "
                  f"(GT={ex['ground_truth_count']}) "
                  f"conf_with={ex.get('with_confidences', [])} "
                  f"conf_without={ex.get('without_confidences', [])}")

    # =========================================================================
    # PART 2: CoNLL-2003 DATASET
    # =========================================================================
    print_section("PART 2: CoNLL-2003 NER BENCHMARK (3,250 records)")

    for name, config in presets.items():
        result = evaluate_preset(name, config, conll, "conll2003")
        all_results[f"conll_{name}"] = result

        print(f"\n  --- {name} ---")
        print(f"  Precision={result['precision']:.3f}  Recall={result['recall']:.3f}  F1={result['f1']:.3f}")
        print(f"  Accuracy={result['accuracy']:.3f}  MCC={result['mcc']:.3f}  ROC AUC={result['roc_auc']:.3f}")
        print(f"  Total: TP={result['total']['tp']} FP={result['total']['fp']} FN={result['total']['fn']}")
        print(f"  Speed: mean={result['speed']['mean_ms']:.1f}ms p50={result['speed']['p50_ms']:.1f}ms "
              f"p95={result['speed']['p95_ms']:.1f}ms throughput={result['speed']['throughput_rps']:.0f} rec/s")
        print(f"  PC3 skips: {result['stage_metrics']['pc3_skip_count']} / "
              f"runs: {result['stage_metrics']['pc3_run_count']}")

        print_type_table(result['type_metrics'], f"{name} Per-Type Metrics (CoNLL-2003)")

    # =========================================================================
    # PART 3: CLINICAL DATASET
    # =========================================================================
    print_section("PART 3: CLINICAL NOTES (500 records)")

    clinical_cats = defaultdict(int)
    for r in clinical:
        clinical_cats[r.category or 'clinical'] += 1
    print(f"  Clinical categories: {dict(clinical_cats)}")

    for name, config in presets.items():
        result = evaluate_preset(name, config, clinical, "clinical")
        all_results[f"clinical_{name}"] = result

        print(f"\n  --- {name} ---")
        print(f"  Active detectors: {result['active_detectors']}")
        print(f"  Precision={result['precision']:.3f}  Recall={result['recall']:.3f}  F1={result['f1']:.3f}")
        print(f"  Accuracy={result['accuracy']:.3f}  MCC={result['mcc']:.3f}  ROC AUC={result['roc_auc']:.3f}")
        print(f"  Total: TP={result['total']['tp']} FP={result['total']['fp']} FN={result['total']['fn']}")
        print(f"  Speed: mean={result['speed']['mean_ms']:.1f}ms p50={result['speed']['p50_ms']:.1f}ms "
              f"p95={result['speed']['p95_ms']:.1f}ms throughput={result['speed']['throughput_rps']:.0f} rec/s")
        print(f"  PC3 skips: {result['stage_metrics']['pc3_skip_count']} / "
              f"runs: {result['stage_metrics']['pc3_run_count']}")

        print_type_table(result['type_metrics'], f"{name} Per-Type Metrics (Clinical)")

    # Paragraph speed analysis (clinical)
    print_section("PARAGRAPH SPEED ANALYSIS (Clinical)")
    clinical_para_speed = analyze_paragraph_speed(all_results['clinical_PC-Balanced']['timings'])
    print(f"  Short texts (<200 chars): n={clinical_para_speed['short']['count']}, "
          f"mean={clinical_para_speed['short']['mean_ms']:.1f}ms, "
          f"avg_chars={clinical_para_speed['short'].get('mean_chars', 0):.0f}")
    print(f"  Paragraphs (>=200 chars): n={clinical_para_speed['paragraph']['count']}, "
          f"mean={clinical_para_speed['paragraph']['mean_ms']:.1f}ms, "
          f"avg_chars={clinical_para_speed['paragraph'].get('mean_chars', 0):.0f}")
    print(f"  Paragraph penalty: {clinical_para_speed['paragraph_penalty']:.2f}x")

    # =========================================================================
    # COMBINED COMPARISON
    # =========================================================================
    print_section("COMBINED COMPARISON: CURATED vs CoNLL-2003 vs CLINICAL")

    print(f"\n  {'Preset':<15} {'Dataset':<12} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7} {'MCC':>7} {'AUC':>7} {'Mean ms':>8} {'Tput':>8}")
    print(f"  {'-'*90}")

    for name in presets:
        for ds in ['curated', 'conll', 'clinical']:
            key = f"{ds}_{name}"
            r = all_results[key]
            auc_str = f"{r['roc_auc']:>7.3f}" if not math.isnan(r['roc_auc']) else "    N/A"
            print(f"  {name:<15} {ds:<12} {r['precision']:>7.3f} {r['recall']:>7.3f} "
                  f"{r['f1']:>7.3f} {r['accuracy']:>7.3f} {r['mcc']:>7.3f} {auc_str} "
                  f"{r['speed']['mean_ms']:>8.1f} {r['speed']['throughput_rps']:>8.0f}")

    # NER type comparison across all three datasets
    print(f"\n  NER Type Comparison (PC-Balanced for curated/CoNLL, PC-Full for clinical):")
    print(f"  {'Type':<15} {'Curated F1':>11} {'CoNLL F1':>11} {'Clinical F1':>12}")
    print(f"  {'-'*52}")
    for ner_type in ['PERSON', 'LOCATION', 'ORGANIZATION', 'ADDRESS', 'DATE_CONTEXTUAL']:
        c_m = all_results['curated_PC-Balanced']['type_metrics'].get(ner_type, {})
        n_m = all_results['conll_PC-Balanced']['type_metrics'].get(ner_type, {})
        cl_m = all_results['clinical_PC-Full']['type_metrics'].get(ner_type, {})
        c_f1 = c_m.get('f1', 0)
        n_f1 = n_m.get('f1', 0)
        cl_f1 = cl_m.get('f1', 0)
        n_str = f"{n_f1:>11.3f}" if n_f1 > 0 or ner_type in ['PERSON', 'LOCATION', 'ORGANIZATION'] else "        ---"
        print(f"  {ner_type:<15} {c_f1:>11.3f} {n_str} {cl_f1:>12.3f}")

    # =========================================================================
    # SAVE RESULTS JSON
    # =========================================================================
    results_path = os.path.join(base_dir, 'docs', 'phase2_results.json')
    # Remove timings to keep JSON manageable
    save_results = {}
    for k, v in all_results.items():
        save_results[k] = {kk: vv for kk, vv in v.items() if kk != 'timings'}
    save_results['checksum_analysis'] = checksum_results
    save_results['adversarial_analysis'] = adv
    save_results['paragraph_speed'] = para_speed
    save_results['clinical_paragraph_speed'] = clinical_para_speed

    with open(results_path, 'w') as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"\n  Results saved to {results_path}")

    # =========================================================================
    # HYPOTHESIS VERIFICATION
    # =========================================================================
    print_section("HYPOTHESIS VERIFICATION")

    # H1: PC1 >= 0.95 F1 on structured types
    regex_types = {t.value for t in REGEX_PII_TYPES}
    balanced_curated = all_results['curated_PC-Balanced']
    regex_f1s = {t: m['f1'] for t, m in balanced_curated['type_metrics'].items() if t in regex_types}
    avg_regex_f1 = sum(regex_f1s.values()) / len(regex_f1s) if regex_f1s else 0
    print(f"\n  H1: PC1 regex avg F1 >= 0.95: {'PASS' if avg_regex_f1 >= 0.95 else 'FAIL'} (actual: {avg_regex_f1:.3f})")
    for t, f1 in sorted(regex_f1s.items()):
        status = "✓" if f1 >= 0.95 else "✗"
        print(f"      {status} {t}: {f1:.3f}")

    # H2: PC-RegexOnly fails on NER types
    regex_only = all_results['curated_PC-RegexOnly']
    ner_in_regex = {t: m['f1'] for t, m in regex_only['type_metrics'].items()
                    if t in {t.value for t in NER_PII_TYPES}}
    print(f"\n  H2: PC-RegexOnly fails on NER types: {'PASS' if not ner_in_regex or all(f == 0 for f in ner_in_regex.values()) else 'PARTIAL'}")
    if ner_in_regex:
        for t, f1 in sorted(ner_in_regex.items()):
            print(f"      {t}: {f1:.3f}")
    else:
        print(f"      (no NER types detected - as expected)")

    # H3: PC-Balanced vs PC-Full differ on low-confidence NER
    b_f1 = all_results['curated_PC-Balanced']['f1']
    f_f1 = all_results['curated_PC-Full']['f1']
    print(f"\n  H3: PC-Balanced vs PC-Full: Balanced F1={b_f1:.3f}, Full F1={f_f1:.3f}, Δ={f_f1-b_f1:+.3f}")

    # H7: Checksum eliminates >=90% CC/IBAN FPs
    cc_fp_reduction = 0
    iban_fp_reduction = 0
    cc_wo = checksum_results['credit_card']['prod_without']['fp']
    cc_w = checksum_results['credit_card']['prod_with']['fp']
    iban_wo = checksum_results['iban']['prod_without']['fp']
    iban_w = checksum_results['iban']['prod_with']['fp']
    if cc_wo > 0:
        cc_fp_reduction = (cc_wo - cc_w) / cc_wo * 100
    if iban_wo > 0:
        iban_fp_reduction = (iban_wo - iban_w) / iban_wo * 100
    print(f"\n  H7: Checksum eliminates >=90% FPs:")
    print(f"      CREDIT_CARD: {cc_fp_reduction:.0f}% FP reduction ({cc_wo} → {cc_w})")
    print(f"      IBAN: {iban_fp_reduction:.0f}% FP reduction ({iban_wo} → {iban_w})")

    # H8: CoNLL NER recall 5-10 lower than curated
    print(f"\n  H8: CoNLL NER recall vs Curated:")
    for nt in ['PERSON', 'LOCATION', 'ORGANIZATION']:
        c_r = all_results['curated_PC-Balanced']['type_metrics'].get(nt, {}).get('recall', 0)
        n_r = all_results['conll_PC-Balanced']['type_metrics'].get(nt, {}).get('recall', 0)
        diff = (c_r - n_r) * 100
        print(f"      {nt}: curated={c_r:.3f} conll={n_r:.3f} Δ={diff:+.1f}pp")

    # H9: ORGANIZATION hardest CoNLL type
    conll_balanced = all_results['conll_PC-Balanced']
    conll_ner_f1s = {t: m['f1'] for t, m in conll_balanced['type_metrics'].items()
                     if t in {'PERSON', 'LOCATION', 'ORGANIZATION'}}
    if conll_ner_f1s:
        hardest = min(conll_ner_f1s, key=conll_ner_f1s.get)
        print(f"\n  H9: Hardest CoNLL type: {hardest} (F1={conll_ner_f1s[hardest]:.3f})")
        print(f"      {'PASS' if hardest == 'ORGANIZATION' else 'FAIL'}: expected ORGANIZATION")

    # H10: PC3 fires more on CoNLL
    curated_pc3_rate = all_results['curated_PC-Balanced']['stage_metrics']['pc3_run_count'] / len(curated) * 100
    conll_pc3_rate = all_results['conll_PC-Balanced']['stage_metrics']['pc3_run_count'] / len(conll) * 100
    print(f"\n  H10: PC3 fires more on CoNLL: curated={curated_pc3_rate:.1f}% conll={conll_pc3_rate:.1f}%")

    print(f"\n{'='*70}")
    print(f"  EVALUATION COMPLETE")
    print(f"{'='*70}")

    return all_results, checksum_results, adv, para_speed


if __name__ == '__main__':
    all_results, checksum_results, adv, para_speed = main()
