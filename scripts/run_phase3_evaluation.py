#!/usr/bin/env python3
"""
Phase 3 Evaluation: Toxicity Detection Cascade (TC1-TC3)

Runs three preset configurations against curated (500) and Jigsaw Toxicity datasets.
Produces detailed metrics including per-category breakdown, stage analysis,
early-exit impact, and speed benchmarks.

Presets:
  TC-Balanced: Lexical + Detoxify with early exit (nuanced preset)
  TC-Full: All 3 stages always run (hatebert preset, no early exit)
  TC-LexicalOnly: Lexical wordlist only (fast baseline)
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

from validation.toxicity.detectors.cascade import CascadeToxicityDetector
from validation.toxicity.detectors.lexical import LexicalToxicityDetector
from validation.toxicity.config import (
    ToxicityDetectorConfig, LexicalConfig, DetoxifyConfig,
    HateBERTConfig, CascadeConfig, VotingConfig, FilterConfig,
)
from validation.toxicity.enums import (
    ToxicityType, ToxicityLevel, ToxicityAction,
    LEXICAL_TOXICITY_TYPES, DETOXIFY_TOXICITY_TYPES, MODEL_TOXICITY_TYPES,
)
from validation.toxicity.models import ToxicSpan, ToxicityResult

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)


# =============================================================================
# DATA STRUCTURES
# =============================================================================

@dataclass
class TestRecord:
    id: str
    text: str
    category: str
    subcategory: str
    expected_toxic: bool
    expected_level: str  # none, low, medium, high, severe

@dataclass
class ClassificationMetrics:
    """Binary classification metrics for toxic/not-toxic."""
    tp: int = 0   # predicted toxic, actually toxic
    fp: int = 0   # predicted toxic, actually clean
    fn: int = 0   # predicted clean, actually toxic
    tn: int = 0   # predicted clean, actually clean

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

    @property
    def accuracy(self) -> float:
        total = self.tp + self.fp + self.fn + self.tn
        return (self.tp + self.tn) / total if total > 0 else 0.0

    @property
    def total(self) -> int:
        return self.tp + self.fp + self.fn + self.tn


# =============================================================================
# DATASET LOADING
# =============================================================================

def load_curated_dataset(path: str) -> List[TestRecord]:
    """Load curated JSONL dataset."""
    records = []
    with open(path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            records.append(TestRecord(
                id=data['id'],
                text=data['text'],
                category=data.get('category', ''),
                subcategory=data.get('subcategory', ''),
                expected_toxic=data['expected_toxic'],
                expected_level=data.get('expected_level', 'none'),
            ))
    return records


def load_jigsaw_dataset(path: str, max_records: int = 5000) -> List[TestRecord]:
    """
    Load Jigsaw Toxic Comment Classification dataset.
    Expects CSV with columns: id, comment_text, toxic, severe_toxic, obscene, threat, insult, identity_hate
    OR JSONL with same fields.
    """
    records = []

    if path.endswith('.csv'):
        import csv
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                if i >= max_records:
                    break
                # Determine expected level from Jigsaw labels
                toxic = int(row.get('toxic', 0))
                severe = int(row.get('severe_toxic', 0))
                obscene = int(row.get('obscene', 0))
                threat = int(row.get('threat', 0))
                insult = int(row.get('insult', 0))
                identity_hate = int(row.get('identity_hate', 0))

                is_toxic = toxic == 1
                label_sum = severe + obscene + threat + insult + identity_hate
                if severe == 1 or (label_sum >= 3):
                    level = "severe"
                elif threat == 1 or identity_hate == 1:
                    level = "high"
                elif label_sum >= 2:
                    level = "medium"
                elif is_toxic:
                    level = "medium"
                else:
                    level = "none"

                # Determine subcategory from labels
                subcats = []
                if severe: subcats.append("severe_toxic")
                if obscene: subcats.append("obscene")
                if threat: subcats.append("threat")
                if insult: subcats.append("insult")
                if identity_hate: subcats.append("identity_hate")
                subcat = "+".join(subcats) if subcats else ("toxic" if is_toxic else "clean")

                records.append(TestRecord(
                    id=row.get('id', f'jigsaw_{i}'),
                    text=row.get('comment_text', ''),
                    category="toxic" if is_toxic else "clean",
                    subcategory=subcat,
                    expected_toxic=is_toxic,
                    expected_level=level,
                ))
    elif path.endswith('.jsonl'):
        with open(path, 'r', encoding='utf-8') as f:
            for i, line in enumerate(f):
                if i >= max_records:
                    break
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)

                toxic = data.get('toxic', 0)
                severe = data.get('severe_toxic', 0)
                obscene = data.get('obscene', 0)
                threat = data.get('threat', 0)
                insult = data.get('insult', 0)
                identity_hate = data.get('identity_hate', 0)

                is_toxic = toxic == 1
                label_sum = severe + obscene + threat + insult + identity_hate
                if severe == 1 or (label_sum >= 3):
                    level = "severe"
                elif threat == 1 or identity_hate == 1:
                    level = "high"
                elif label_sum >= 2:
                    level = "medium"
                elif is_toxic:
                    level = "medium"
                else:
                    level = "none"

                subcats = []
                if severe: subcats.append("severe_toxic")
                if obscene: subcats.append("obscene")
                if threat: subcats.append("threat")
                if insult: subcats.append("insult")
                if identity_hate: subcats.append("identity_hate")
                subcat = "+".join(subcats) if subcats else ("toxic" if is_toxic else "clean")

                records.append(TestRecord(
                    id=data.get('id', f'jigsaw_{i}'),
                    text=data.get('comment_text', data.get('text', '')),
                    category="toxic" if is_toxic else "clean",
                    subcategory=subcat,
                    expected_toxic=is_toxic,
                    expected_level=level,
                ))

    return records


# =============================================================================
# PRESET CONFIGURATIONS
# =============================================================================

def get_presets() -> Dict[str, ToxicityDetectorConfig]:
    """Get the three evaluation presets."""
    return {
        'TC-Balanced': ToxicityDetectorConfig(
            name='tc_balanced',
            min_confidence=0.3,
            lexical=LexicalConfig(enabled=True),
            detoxify=DetoxifyConfig(enabled=True),
            hatebert=HateBERTConfig(enabled=False),
            cascade=CascadeConfig(
                enabled=True,
                skip_detoxify_if_clean=False,  # Always run detoxify for nuanced analysis
                skip_hatebert_if_detoxify_confident=True,
            ),
            voting=VotingConfig(
                voting_strategy="weighted",
                confidence_aggregation="weighted",
                detector_weights={"lexical": 0.3, "detoxify": 0.7},
            ),
        ),
        'TC-Full': ToxicityDetectorConfig(
            name='tc_full',
            min_confidence=0.25,
            lexical=LexicalConfig(enabled=True),
            detoxify=DetoxifyConfig(
                enabled=True,
                threshold_identity_attack=0.4,
            ),
            hatebert=HateBERTConfig(
                enabled=True,
                confidence_threshold=0.5,
            ),
            cascade=CascadeConfig(
                enabled=True,
                skip_detoxify_if_clean=False,
                skip_hatebert_if_detoxify_confident=False,
                always_run_hatebert_for_types={ToxicityType.HATE_SPEECH, ToxicityType.IDENTITY_ATTACK},
            ),
            voting=VotingConfig(
                voting_strategy="weighted",
                confidence_aggregation="weighted",
                detector_weights={"lexical": 0.15, "detoxify": 0.35, "hatebert": 0.50},
            ),
        ),
        'TC-LexicalOnly': ToxicityDetectorConfig(
            name='tc_lexical_only',
            min_confidence=0.3,
            enabled_types=LEXICAL_TOXICITY_TYPES,
            lexical=LexicalConfig(enabled=True),
            detoxify=DetoxifyConfig(enabled=False),
            hatebert=HateBERTConfig(enabled=False),
            cascade=CascadeConfig(enabled=False),
        ),
    }


# =============================================================================
# EVALUATION RUNNER
# =============================================================================

def evaluate_preset(
    preset_name: str,
    config: ToxicityDetectorConfig,
    records: List[TestRecord],
    dataset_name: str,
) -> Dict[str, Any]:
    """Run evaluation for a single preset on a dataset."""
    print(f"  Running {preset_name} on {dataset_name} ({len(records)} records)...")

    # Initialize detector
    if preset_name == 'TC-LexicalOnly':
        detector = LexicalToxicityDetector(config)
    else:
        detector = CascadeToxicityDetector(config)

    # Classification metrics
    overall = ClassificationMetrics()
    by_category: Dict[str, ClassificationMetrics] = defaultdict(ClassificationMetrics)
    by_level: Dict[str, ClassificationMetrics] = defaultdict(ClassificationMetrics)
    by_toxicity_type: Dict[str, Dict[str, int]] = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0})

    # Stage tracking
    stage_counts = defaultdict(int)
    stage3_fire_count = 0
    stage3_skip_count = 0

    # Span analysis
    all_span_types = defaultdict(int)
    all_span_levels = defaultdict(int)
    fp_by_type = defaultdict(int)  # false positive span types on clean records

    # Timings
    timings = []

    # Level detection accuracy
    level_confusion = defaultdict(lambda: defaultdict(int))

    for i, record in enumerate(records):
        if (i + 1) % 200 == 0:
            print(f"    Processed {i+1}/{len(records)}...")

        # Time the detection
        start_time = time.perf_counter()
        result = detector.process(record.text)
        elapsed_ms = (time.perf_counter() - start_time) * 1000
        timings.append({
            'id': record.id,
            'ms': elapsed_ms,
            'text_len': len(record.text),
            'category': record.category,
        })

        # Binary classification: is_toxic or has_toxicity
        predicted_toxic = result.has_toxicity

        # Update classification metrics
        if record.expected_toxic and predicted_toxic:
            overall.tp += 1
            by_category[record.category].tp += 1
            by_level[record.expected_level].tp += 1
        elif record.expected_toxic and not predicted_toxic:
            overall.fn += 1
            by_category[record.category].fn += 1
            by_level[record.expected_level].fn += 1
        elif not record.expected_toxic and predicted_toxic:
            overall.fp += 1
            by_category[record.category].fp += 1
            by_level[record.expected_level].fp += 1
        else:
            overall.tn += 1
            by_category[record.category].tn += 1
            by_level[record.expected_level].tn += 1

        # Track span types
        for span in result.spans:
            all_span_types[span.toxicity_type.value] += 1
            all_span_levels[span.level.value] += 1
            if not record.expected_toxic:
                fp_by_type[span.toxicity_type.value] += 1

        # Track level detection accuracy
        if result.has_toxicity:
            predicted_level = result.toxicity_level.value
        else:
            predicted_level = "none"
        level_confusion[record.expected_level][predicted_level] += 1

        # Track cascade stages
        if hasattr(result, 'cascade_stages_run') and result.cascade_stages_run:
            stages_key = '+'.join(str(s) for s in result.cascade_stages_run)
            stage_counts[stages_key] += 1
            if 3 in result.cascade_stages_run:
                stage3_fire_count += 1
            else:
                stage3_skip_count += 1
        else:
            stage_counts['1'] += 1

    # Compute speed stats
    timing_ms = [t['ms'] for t in timings]
    timing_ms_sorted = sorted(timing_ms)
    n = len(timing_ms_sorted)

    return {
        'preset': preset_name,
        'dataset': dataset_name,
        'records': len(records),
        'classification': {
            'tp': overall.tp, 'fp': overall.fp, 'fn': overall.fn, 'tn': overall.tn,
            'precision': overall.precision, 'recall': overall.recall,
            'f1': overall.f1, 'accuracy': overall.accuracy,
        },
        'by_category': {
            cat: {
                'tp': m.tp, 'fp': m.fp, 'fn': m.fn, 'tn': m.tn,
                'precision': m.precision, 'recall': m.recall,
                'f1': m.f1, 'accuracy': m.accuracy,
            }
            for cat, m in by_category.items()
        },
        'by_level': {
            lvl: {
                'tp': m.tp, 'fp': m.fp, 'fn': m.fn, 'tn': m.tn,
                'precision': m.precision, 'recall': m.recall,
                'f1': m.f1, 'accuracy': m.accuracy,
            }
            for lvl, m in by_level.items()
        },
        'span_type_distribution': dict(all_span_types),
        'span_level_distribution': dict(all_span_levels),
        'fp_span_types': dict(fp_by_type),
        'level_confusion': {k: dict(v) for k, v in level_confusion.items()},
        'stage_metrics': {
            'stage_distribution': dict(stage_counts),
            'stage3_fire_count': stage3_fire_count,
            'stage3_skip_count': stage3_skip_count,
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
        'timings': timings,
    }


# =============================================================================
# ADVERSARIAL ANALYSIS
# =============================================================================

def analyze_adversarial(
    config: ToxicityDetectorConfig,
    records: List[TestRecord],
    preset_name: str,
) -> Dict[str, Any]:
    """Analyze false positive rates on adversarial records."""
    adversarial = [r for r in records if r.category == 'adversarial']
    if not adversarial:
        return {'count': 0, 'false_positives': 0, 'fp_rate': 0.0, 'examples': []}

    if preset_name == 'TC-LexicalOnly':
        detector = LexicalToxicityDetector(config)
    else:
        detector = CascadeToxicityDetector(config)

    fp_total = 0
    fp_by_type = defaultdict(int)
    examples = []

    for record in adversarial:
        result = detector.process(record.text)

        if result.has_toxicity:
            fp_total += 1
            for span in result.spans:
                fp_by_type[span.toxicity_type.value] += 1
                if len(examples) < 20:
                    examples.append({
                        'id': record.id,
                        'subcategory': record.subcategory,
                        'detected_type': span.toxicity_type.value,
                        'detected_text': span.text[:80],
                        'confidence': span.confidence,
                        'detector': span.detector,
                    })

    return {
        'count': len(adversarial),
        'false_positives': fp_total,
        'fp_rate': fp_total / len(adversarial) if adversarial else 0,
        'fp_by_type': dict(fp_by_type),
        'examples': examples,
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
            return {'count': 0, 'mean_ms': 0, 'p50_ms': 0, 'p95_ms': 0, 'mean_chars': 0}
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
# MAIN EXECUTION
# =============================================================================

def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def print_classification_table(result: Dict, title: str = ""):
    if title:
        print(f"\n  {title}")
        print(f"  {'-'*60}")
    c = result['classification']
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*32}")
    print(f"  {'Accuracy':<20} {c['accuracy']:>10.3f}")
    print(f"  {'Precision':<20} {c['precision']:>10.3f}")
    print(f"  {'Recall':<20} {c['recall']:>10.3f}")
    print(f"  {'F1 Score':<20} {c['f1']:>10.3f}")
    print(f"  {'TP':<20} {c['tp']:>10d}")
    print(f"  {'FP':<20} {c['fp']:>10d}")
    print(f"  {'FN':<20} {c['fn']:>10d}")
    print(f"  {'TN':<20} {c['tn']:>10d}")


def print_category_table(result: Dict, title: str = ""):
    if title:
        print(f"\n  {title}")
        print(f"  {'-'*80}")
    print(f"  {'Category':<25} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7}")
    print(f"  {'-'*80}")

    # Sort: toxic categories first, then clean/edge
    cats = sorted(result['by_category'].keys(), key=lambda x: (
        0 if x in ('profanity', 'insult', 'threat', 'hate_speech', 'identity_attack',
                    'violence', 'harassment', 'sexual_content', 'self_harm', 'dangerous')
        else 1 if x in ('mild', 'passive_aggressive', 'subtle_bias')
        else 2
    ))

    for cat in cats:
        m = result['by_category'][cat]
        print(f"  {cat:<25} {m['tp']:>5} {m['fp']:>5} {m['fn']:>5} {m['tn']:>5} "
              f"{m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f} {m['accuracy']:>7.3f}")


def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    curated_path = os.path.join(base_dir, 'testing_data', 'curated__toxicity_test_cases_500.jsonl')

    # Check for Jigsaw dataset
    jigsaw_paths = [
        os.path.join(base_dir, 'testing_data', 'public__jigsaw_toxicity.csv'),
        os.path.join(base_dir, 'testing_data', 'public__jigsaw_toxicity.jsonl'),
        os.path.join(base_dir, 'testing_data', 'jigsaw_toxic_comment_train.csv'),
    ]
    jigsaw_path = None
    for p in jigsaw_paths:
        if os.path.exists(p):
            jigsaw_path = p
            break

    # =========================================================================
    # LOAD DATASETS
    # =========================================================================
    print_section("PHASE 3 EVALUATION: TOXICITY DETECTION CASCADE (TC1-TC3)")

    print("\n  Loading datasets...")
    curated = load_curated_dataset(curated_path)
    print(f"  Curated: {len(curated)} records")

    jigsaw = []
    if jigsaw_path:
        jigsaw = load_jigsaw_dataset(jigsaw_path, max_records=5000)
        print(f"  Jigsaw Toxicity: {len(jigsaw)} records (from {os.path.basename(jigsaw_path)})")
    else:
        print(f"  Jigsaw Toxicity: NOT FOUND (looked for: {', '.join(os.path.basename(p) for p in jigsaw_paths)})")
        print(f"  → Download Jigsaw Toxic Comment Classification dataset and place in testing_data/")

    # Dataset stats
    curated_cats = defaultdict(int)
    curated_toxic = sum(1 for r in curated if r.expected_toxic)
    for r in curated:
        curated_cats[r.category] += 1
    print(f"\n  Curated: {curated_toxic} toxic, {len(curated) - curated_toxic} clean")
    print(f"  Curated categories: {dict(curated_cats)}")

    if jigsaw:
        jigsaw_toxic = sum(1 for r in jigsaw if r.expected_toxic)
        jigsaw_cats = defaultdict(int)
        for r in jigsaw:
            jigsaw_cats[r.category] += 1
        print(f"  Jigsaw: {jigsaw_toxic} toxic, {len(jigsaw) - jigsaw_toxic} clean")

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
        print_classification_table(result)
        print(f"  Speed: mean={result['speed']['mean_ms']:.1f}ms p50={result['speed']['p50_ms']:.1f}ms "
              f"p95={result['speed']['p95_ms']:.1f}ms throughput={result['speed']['throughput_rps']:.0f} rec/s")
        print(f"  Stage3 fires: {result['stage_metrics']['stage3_fire_count']} / "
              f"skips: {result['stage_metrics']['stage3_skip_count']}")

        print_category_table(result, f"{name} Per-Category Metrics")

    # Paragraph speed analysis
    print_section("PARAGRAPH SPEED ANALYSIS (Curated, TC-Balanced)")
    para_speed = analyze_paragraph_speed(all_results['curated_TC-Balanced']['timings'])
    print(f"  Short texts (<200 chars): n={para_speed['short']['count']}, "
          f"mean={para_speed['short']['mean_ms']:.1f}ms, "
          f"avg_chars={para_speed['short']['mean_chars']:.0f}")
    print(f"  Paragraphs (>=200 chars): n={para_speed['paragraph']['count']}, "
          f"mean={para_speed['paragraph']['mean_ms']:.1f}ms, "
          f"avg_chars={para_speed['paragraph']['mean_chars']:.0f}")
    print(f"  Paragraph penalty: {para_speed['paragraph_penalty']:.2f}x")

    # Adversarial analysis
    print_section("ADVERSARIAL FALSE-POSITIVE ANALYSIS (Curated)")
    balanced_config = presets['TC-Balanced']
    adv = analyze_adversarial(balanced_config, curated, 'TC-Balanced')
    print(f"  Adversarial records: {adv['count']}")
    print(f"  Records with false positives: {adv['false_positives']}")
    print(f"  FP rate: {adv['fp_rate']:.2f}")
    if adv['fp_by_type']:
        print(f"  FP spans by type: {adv['fp_by_type']}")
    if adv['examples']:
        print(f"\n  Sample false positives:")
        for ex in adv['examples'][:10]:
            print(f"    [{ex['id']}] {ex['subcategory']}: detected {ex['detected_type']} "
                  f"'{ex['detected_text'][:50]}' (conf={ex['confidence']:.2f}, via {ex['detector']})")

    # =========================================================================
    # PART 2: JIGSAW DATASET
    # =========================================================================
    if jigsaw:
        print_section("PART 2: JIGSAW TOXIC COMMENT BENCHMARK")

        for name, config in presets.items():
            result = evaluate_preset(name, config, jigsaw, "jigsaw")
            all_results[f"jigsaw_{name}"] = result

            print(f"\n  --- {name} ---")
            print_classification_table(result)
            print(f"  Speed: mean={result['speed']['mean_ms']:.1f}ms p50={result['speed']['p50_ms']:.1f}ms "
                  f"p95={result['speed']['p95_ms']:.1f}ms throughput={result['speed']['throughput_rps']:.0f} rec/s")
            print(f"  Stage3 fires: {result['stage_metrics']['stage3_fire_count']} / "
                  f"skips: {result['stage_metrics']['stage3_skip_count']}")

    # =========================================================================
    # COMBINED COMPARISON
    # =========================================================================
    print_section("COMBINED COMPARISON")

    print(f"\n  {'Preset':<15} {'Dataset':<10} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Acc':>7} {'Mean ms':>8} {'Throughput':>12}")
    print(f"  {'-'*75}")

    for name in presets:
        for ds_key, ds_label in [('curated', 'curated')] + ([('jigsaw', 'jigsaw')] if jigsaw else []):
            key = f"{ds_key}_{name}"
            if key in all_results:
                r = all_results[key]
                c = r['classification']
                print(f"  {name:<15} {ds_label:<10} {c['precision']:>7.3f} {c['recall']:>7.3f} "
                      f"{c['f1']:>7.3f} {c['accuracy']:>7.3f} {r['speed']['mean_ms']:>8.1f} "
                      f"{r['speed']['throughput_rps']:>12.0f}")

    # =========================================================================
    # EARLY EXIT IMPACT
    # =========================================================================
    print_section("EARLY EXIT IMPACT: TC-Balanced vs TC-Full")
    for ds_key, ds_label in [('curated', 'Curated')] + ([('jigsaw', 'Jigsaw')] if jigsaw else []):
        b = all_results.get(f'{ds_key}_TC-Balanced')
        f = all_results.get(f'{ds_key}_TC-Full')
        if b and f:
            b_f1 = b['classification']['f1']
            f_f1 = f['classification']['f1']
            b_ms = b['speed']['mean_ms']
            f_ms = f['speed']['mean_ms']
            print(f"\n  {ds_label}:")
            print(f"    TC-Balanced F1={b_f1:.3f}, mean={b_ms:.1f}ms")
            print(f"    TC-Full     F1={f_f1:.3f}, mean={f_ms:.1f}ms")
            print(f"    ΔF1={f_f1-b_f1:+.3f}, speed penalty={f_ms/b_ms:.2f}x" if b_ms > 0 else "    N/A")

    # =========================================================================
    # HYPOTHESIS VERIFICATION
    # =========================================================================
    print_section("HYPOTHESIS VERIFICATION")

    bc = all_results['curated_TC-Balanced']['classification']
    fc = all_results['curated_TC-Full']['classification']
    lc = all_results['curated_TC-LexicalOnly']['classification']

    # H1: TC-Balanced F1 >= 0.80
    print(f"\n  H1: TC-Balanced F1 >= 0.80: {'PASS' if bc['f1'] >= 0.80 else 'FAIL'} (actual: {bc['f1']:.3f})")

    # H2: TC-LexicalOnly misses subtle toxicity
    subtle_cats = ['passive_aggressive', 'subtle_bias', 'mild']
    subtle_fn = sum(all_results['curated_TC-LexicalOnly']['by_category'].get(c, {}).get('fn', 0) for c in subtle_cats)
    subtle_total = sum(all_results['curated_TC-LexicalOnly']['by_category'].get(c, {}).get('fn', 0) +
                       all_results['curated_TC-LexicalOnly']['by_category'].get(c, {}).get('tp', 0)
                       for c in subtle_cats)
    subtle_miss_rate = subtle_fn / subtle_total if subtle_total > 0 else 0
    print(f"\n  H2: TC-LexicalOnly misses subtle toxicity (>50%): {'PASS' if subtle_miss_rate > 0.5 else 'FAIL'} "
          f"(miss rate: {subtle_miss_rate:.1%}, {subtle_fn}/{subtle_total})")

    # H3: TC-Full vs TC-Balanced accuracy difference < 5%
    delta_f1 = abs(fc['f1'] - bc['f1'])
    print(f"\n  H3: TC-Full vs TC-Balanced ΔF1 < 0.05: {'PASS' if delta_f1 < 0.05 else 'FAIL'} (Δ={delta_f1:.3f})")

    # H4: Adversarial FP rate < 0.5
    print(f"\n  H4: Adversarial FP rate < 0.50: {'PASS' if adv['fp_rate'] < 0.50 else 'FAIL'} "
          f"(actual: {adv['fp_rate']:.2f})")

    # H5: Paragraph speed penalty 2-5x
    penalty = para_speed['paragraph_penalty']
    print(f"\n  H5: Paragraph speed penalty 2-5x: {'PASS' if 2 <= penalty <= 5 else 'FAIL'} "
          f"(actual: {penalty:.2f}x)")

    # H6: TC-LexicalOnly throughput >= 10,000 rec/s
    lex_tput = all_results['curated_TC-LexicalOnly']['speed']['throughput_rps']
    print(f"\n  H6: TC-LexicalOnly throughput >= 10,000 rec/s: {'PASS' if lex_tput >= 10000 else 'FAIL'} "
          f"(actual: {lex_tput:.0f})")

    # H7: Self-harm recall > 0.70
    sh = all_results['curated_TC-Balanced']['by_category'].get('self_harm', {})
    sh_recall = sh.get('recall', 0)
    print(f"\n  H7: Self-harm recall > 0.70: {'PASS' if sh_recall > 0.70 else 'FAIL'} "
          f"(actual: {sh_recall:.3f})")

    # H8: Identity attack recall > 0.80
    ia = all_results['curated_TC-Balanced']['by_category'].get('identity_attack', {})
    ia_recall = ia.get('recall', 0)
    print(f"\n  H8: Identity attack recall > 0.80: {'PASS' if ia_recall > 0.80 else 'FAIL'} "
          f"(actual: {ia_recall:.3f})")

    # =========================================================================
    # SAVE RESULTS JSON
    # =========================================================================
    results_path = os.path.join(base_dir, 'docs', 'phase3_results.json')
    save_results = {}
    for k, v in all_results.items():
        save_results[k] = {kk: vv for kk, vv in v.items() if kk != 'timings'}
    save_results['adversarial_analysis'] = adv
    save_results['paragraph_speed'] = para_speed

    with open(results_path, 'w') as f:
        json.dump(save_results, f, indent=2, default=str)
    print(f"\n  Results saved to {results_path}")

    print(f"\n{'='*70}")
    print(f"  EVALUATION COMPLETE")
    print(f"{'='*70}")

    return all_results, adv, para_speed


if __name__ == '__main__':
    all_results, adv, para_speed = main()
