#!/usr/bin/env python3
"""
Phase 2 Evaluation: ab-ai Standalone — FAIR variant.

Re-runs ab-ai/pii_model standalone against the same three datasets, but applies
two methodological fixes that address harness-side friction identified in the
academic write-up:

    FIX 1 — Restricted label mapping.
        The production LABEL_MAPPING in src/validation/pii/detectors/abai.py
        collapses several fine-grained native labels into PERSON as expedient
        catch-alls. Specifically, PREFIX (honorifics like "Dr.", "Mr.",
        "Patient"), USERNAME, PASSWORD, URL, AMOUNT, PIN, AGE, GENDER, and SEX
        all map to PERSON, but none of these are annotated as PERSON in the
        evaluation ground truth. Each correctly-identified instance therefore
        becomes a guaranteed FP. The restricted mapping used here drops these
        entries (leaves them unmapped, i.e., ignored), retaining only the
        mappings where the native label is semantically a subtype of the
        coarse PIIType.

    FIX 2 — Adjacent same-type span merging.
        ab-ai emits FIRSTNAME + LASTNAME as two separate predictions on
        multi-token names. Our coarse PIIType schema has a single PERSON span
        for "Michael Thompson", so the matcher's >=50% overlap rule usually
        binds only one of the two predictions, converting the other into an
        FP. This script merges adjacent same-type predictions whose gap is
        purely whitespace/simple punctuation (<= 3 chars) into a single span
        before running the evaluation matcher.

Outputs:
    docs/phase2_abai_fair_results.json

The original (naive) results remain at docs/phase2_abai_only_results.json.
"""

import json
import sys
import os
import time
import logging
from collections import defaultdict
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Set

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from validation.pii.detectors.abai import AbAIPIIDetector
from validation.pii.config import PIIDetectorConfig
from validation.pii.enums import PIIType
from validation.pii.models import PIIEntity

from sklearn.metrics import roc_auc_score, matthews_corrcoef
import math

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# FIX 1: Restricted label mapping
# ---------------------------------------------------------------------------
RESTRICTED_LABEL_MAPPING = {
    # Name parts — legitimate PERSON subtypes
    "FIRSTNAME": PIIType.PERSON,
    "LASTNAME": PIIType.PERSON,
    "MIDDLENAME": PIIType.PERSON,
    "ACCOUNTNAME": PIIType.PERSON,

    # Dates
    "DOB": PIIType.DATE_OF_BIRTH,
    "DATE": PIIType.DATE_CONTEXTUAL,

    # Contact
    "EMAIL": PIIType.EMAIL,
    "PHONENUMBER": PIIType.PHONE,

    # Financial
    "CREDITCARDNUMBER": PIIType.CREDIT_CARD,
    "CREDITCARDCVV": PIIType.CREDIT_CARD,
    "CREDITCARDISSUER": PIIType.ORGANIZATION,
    "ACCOUNTNUMBER": PIIType.CREDIT_CARD,
    "IBAN": PIIType.IBAN,

    # Address
    "STREET": PIIType.ADDRESS,
    "BUILDINGNUMBER": PIIType.ADDRESS,
    "CITY": PIIType.LOCATION,
    "STATE": PIIType.LOCATION,
    "COUNTY": PIIType.LOCATION,
    "ZIPCODE": PIIType.ADDRESS,
    "SECONDARYADDRESS": PIIType.ADDRESS,

    # Other
    "COMPANYNAME": PIIType.ORGANIZATION,
    "SSN": PIIType.SSN,

    # Intentionally DROPPED (were mapped to PERSON in the production detector):
    #   PREFIX, USERNAME, PASSWORD, URL, AMOUNT, PIN, AGE, GENDER, SEX
    # These are not annotated as PERSON in our ground truth, so projecting
    # them to PERSON produces guaranteed false positives.
}


class AbAIPIIDetectorFair(AbAIPIIDetector):
    """ab-ai detector with the restricted label mapping applied."""
    LABEL_MAPPING = RESTRICTED_LABEL_MAPPING


# ---------------------------------------------------------------------------
# FIX 2: Adjacent same-type span merging
# ---------------------------------------------------------------------------
_GAP_PUNCT = set(" \t\n,.-")


def merge_adjacent_same_type(
    entities: List[PIIEntity],
    text: str,
    max_gap: int = 3,
) -> List[PIIEntity]:
    """Merge adjacent same-type predictions separated only by whitespace or
    simple punctuation.

    Example:
        [PERSON "Michael" (8,15), PERSON "Thompson" (16,24)]
        -> [PERSON "Michael Thompson" (8,24)]
    """
    if not entities:
        return entities
    sorted_ents = sorted(entities, key=lambda e: (e.start, e.end))
    merged: List[PIIEntity] = [sorted_ents[0]]
    for ent in sorted_ents[1:]:
        prev = merged[-1]
        if ent.pii_type == prev.pii_type and ent.start >= prev.end:
            gap = text[prev.end:ent.start]
            if len(gap) <= max_gap and all(c in _GAP_PUNCT for c in gap):
                merged[-1] = PIIEntity(
                    text=text[prev.start:ent.end],
                    pii_type=prev.pii_type,
                    start=prev.start,
                    end=ent.end,
                    confidence=max(prev.confidence, ent.confidence),
                    detector=prev.detector,
                    validated=prev.validated,
                )
                continue
        merged.append(ent)
    return merged


# ---------------------------------------------------------------------------
# Data structures + matching (copied from the naive script for direct
# comparability; any change here would invalidate the comparison)
# ---------------------------------------------------------------------------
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


def load_dataset(path: str) -> List[TestRecord]:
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


def span_overlap(s1: int, e1: int, s2: int, e2: int) -> float:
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
    metrics: Dict[str, TypeMetrics] = defaultdict(TypeMetrics)
    gt_matched = set()

    for pi, pred in enumerate(predictions):
        pred_type = pred.pii_type.value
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
            metrics[pred_type].tp += 1
            gt_matched.add(best_gt_idx)
        else:
            metrics[pred_type].fp += 1

    for gi, gt in enumerate(ground_truth):
        if gi not in gt_matched:
            metrics[gt.pii_type].fn += 1

    return metrics


def evaluate_abai_fair(
    detector: AbAIPIIDetectorFair,
    records: List[TestRecord],
    dataset_name: str,
) -> Dict[str, Any]:
    print(f"  Running ab-ai (fair) on {dataset_name} ({len(records)} records)...")

    evaluable_types: Set[str] = set()
    for r in records:
        for a in r.annotations:
            evaluable_types.add(a.pii_type)

    type_metrics: Dict[str, TypeMetrics] = defaultdict(TypeMetrics)
    timings = []
    category_metrics: Dict[str, Dict[str, TypeMetrics]] = defaultdict(lambda: defaultdict(TypeMetrics))

    record_level_labels: Dict[str, List[int]] = defaultdict(list)
    record_level_preds: Dict[str, List[int]] = defaultdict(list)
    record_level_scores: Dict[str, List[float]] = defaultdict(list)

    merge_stats = {'pre_merge': 0, 'post_merge': 0}

    for i, record in enumerate(records):
        if (i + 1) % 250 == 0:
            print(f"    Processed {i+1}/{len(records)}...")

        start_time = time.perf_counter()
        raw_entities = detector.detect(record.text)
        entities = merge_adjacent_same_type(raw_entities, record.text)
        elapsed_ms = (time.perf_counter() - start_time) * 1000

        merge_stats['pre_merge'] += len(raw_entities)
        merge_stats['post_merge'] += len(entities)

        timings.append({
            'id': record.id,
            'ms': elapsed_ms,
            'text_len': len(record.text),
            'category': record.category,
        })

        record_metrics = match_entities(entities, record.annotations, evaluable_types)
        for pii_type, m in record_metrics.items():
            type_metrics[pii_type].tp += m.tp
            type_metrics[pii_type].fp += m.fp
            type_metrics[pii_type].fn += m.fn
            category_metrics[record.category][pii_type].tp += m.tp
            category_metrics[record.category][pii_type].fp += m.fp
            category_metrics[record.category][pii_type].fn += m.fn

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
            record_level_labels[t].append(1 if t in gt_types_in_record else 0)
            record_level_preds[t].append(1 if t in pred_types_in_record else 0)
            record_level_scores[t].append(pred_max_conf.get(t, 0.0))

    total_tp = sum(m.tp for m in type_metrics.values())
    total_fp = sum(m.fp for m in type_metrics.values())
    total_fn = sum(m.fn for m in type_metrics.values())
    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    all_labels, all_preds, all_scores = [], [], []
    for t in evaluable_types:
        all_labels.extend(record_level_labels[t])
        all_preds.extend(record_level_preds[t])
        all_scores.extend(record_level_scores[t])

    rl_tp = sum(1 for l, p in zip(all_labels, all_preds) if l == 1 and p == 1)
    rl_tn = sum(1 for l, p in zip(all_labels, all_preds) if l == 0 and p == 0)
    rl_fp = sum(1 for l, p in zip(all_labels, all_preds) if l == 0 and p == 1)
    rl_fn = sum(1 for l, p in zip(all_labels, all_preds) if l == 1 and p == 0)
    rl_total = rl_tp + rl_tn + rl_fp + rl_fn
    accuracy = (rl_tp + rl_tn) / rl_total if rl_total > 0 else 0.0

    try:
        mcc = matthews_corrcoef(all_labels, all_preds)
    except Exception:
        mcc = 0.0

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
        'preset': 'abai_fair',
        'dataset': dataset_name,
        'records': len(records),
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
        'merge_stats': {
            'pre_merge_predictions': merge_stats['pre_merge'],
            'post_merge_predictions': merge_stats['post_merge'],
            'merged_away': merge_stats['pre_merge'] - merge_stats['post_merge'],
        },
    }


def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_type_table(type_metrics: Dict[str, Dict], title: str = ""):
    if title:
        print(f"\n  {title}")
        print(f"  {'-'*64}")
    print(f"  {'Type':<20} {'TP':>5} {'FP':>5} {'FN':>5} {'Prec':>7} {'Rec':>7} {'F1':>7}")
    print(f"  {'-'*64}")
    for t in sorted(type_metrics.keys()):
        m = type_metrics[t]
        print(f"  {t:<20} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} "
              f"{m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f}")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    curated_path = os.path.join(base_dir, 'testing_data', 'curated__pii_test_cases_500.jsonl')
    conll_path = os.path.join(base_dir, 'testing_data', 'public__coNLL2003_3250.jsonl')
    clinical_path = os.path.join(base_dir, 'testing_data', 'curated__clinical_500.jsonl')

    print_section("PHASE 2 ab-ai STANDALONE EVALUATION (FAIR)")
    print("  Fixes applied:")
    print("    1) Restricted label mapping: drop PREFIX/USERNAME/PASSWORD/URL/")
    print("       AMOUNT/PIN/AGE/GENDER/SEX from the PERSON collapse")
    print("    2) Merge adjacent same-type predictions before matching")
    print("\n  Loading datasets...")
    curated = load_dataset(curated_path)
    conll = load_dataset(conll_path)
    clinical = load_dataset(clinical_path)
    print(f"  Curated: {len(curated)} records")
    print(f"  CoNLL-2003: {len(conll)} records")
    print(f"  Clinical: {len(clinical)} records")

    config = PIIDetectorConfig(
        name='abai_fair',
        min_confidence=0.60,
        enabled_types=set(PIIType),
    )

    print("\n  Loading ab-ai/pii_model (fair wrapper)...")
    detector = AbAIPIIDetectorFair(config)

    all_results = {}
    for ds_name, ds in [('curated', curated), ('conll', conll), ('clinical', clinical)]:
        print_section(f"DATASET: {ds_name}")
        result = evaluate_abai_fair(detector, ds, ds_name)
        all_results[f"{ds_name}_abai_fair"] = result

        print(f"\n  Precision={result['precision']:.3f}  Recall={result['recall']:.3f}  F1={result['f1']:.3f}")
        print(f"  Accuracy={result['accuracy']:.3f}  MCC={result['mcc']:.3f}  "
              f"ROC AUC={result['roc_auc'] if not math.isnan(result['roc_auc']) else 'NaN'}")
        print(f"  Total: TP={result['total']['tp']} FP={result['total']['fp']} FN={result['total']['fn']}")
        print(f"  Merged: {result['merge_stats']['merged_away']} adjacent same-type predictions "
              f"(pre={result['merge_stats']['pre_merge_predictions']}, "
              f"post={result['merge_stats']['post_merge_predictions']})")
        print(f"  Speed: mean={result['speed']['mean_ms']:.1f}ms p50={result['speed']['p50_ms']:.1f}ms "
              f"p95={result['speed']['p95_ms']:.1f}ms throughput={result['speed']['throughput_rps']:.1f} rec/s")
        print_type_table(result['type_metrics'], f"ab-ai (fair) Per-Type Metrics ({ds_name})")

    results_path = os.path.join(base_dir, 'docs', 'phase2_abai_fair_results.json')
    with open(results_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f"\n  Results saved to {results_path}")

    # Compare the three configurations side-by-side.
    print_section("SUMMARY: ab-ai FAIR vs ab-ai NAIVE vs CASCADE (PC-Balanced)")
    naive_path = os.path.join(base_dir, 'docs', 'phase2_abai_only_results.json')
    cascade_path = os.path.join(base_dir, 'docs', 'phase2_results.json')
    naive = json.load(open(naive_path)) if os.path.exists(naive_path) else {}
    cascade = json.load(open(cascade_path)) if os.path.exists(cascade_path) else {}

    print(f"\n  {'Dataset':<12} {'Config':<16} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7} {'MCC':>7} {'Mean ms':>8}")
    print(f"  {'-'*90}")
    for ds in ['curated', 'conll', 'clinical']:
        sources = [
            ('ab-ai naive', naive.get(f"{ds}_abai_only")),
            ('ab-ai fair', all_results.get(f"{ds}_abai_fair")),
            ('PC-Balanced', cascade.get(f"{ds}_PC-Balanced")),
        ]
        for label, r in sources:
            if not r:
                continue
            mcc = r.get('mcc', 0.0)
            print(f"  {ds:<12} {label:<16} {r['precision']:>7.3f} {r['recall']:>7.3f} "
                  f"{r['f1']:>7.3f} {r['accuracy']:>7.3f} {mcc:>7.3f} "
                  f"{r['speed']['mean_ms']:>8.1f}")

    return all_results


if __name__ == '__main__':
    main()
