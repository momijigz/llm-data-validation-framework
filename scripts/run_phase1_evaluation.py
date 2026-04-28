#!/usr/bin/env python3
"""
Phase 1 Evaluation: Deduplication Cascade (DC1-DC3)

Runs three preset configurations against the curated 500-record benchmark.
Produces detailed metrics including per-category breakdown and speed/throughput data.
"""

import json
import sys
import os
import time
import logging
from collections import defaultdict
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from validation.deduplication.config import (
    CascadeDeduplicationConfig,
    DeduplicationConfig,
    MinHashConfig,
    SemanticConfig,
    HashAlgorithm,
)
from validation.deduplication.detectors.cascade import CascadeDeduplicator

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
    group: str
    expected_duplicate: bool


@dataclass
class GroupMetrics:
    """Metrics for a single duplicate group."""
    group_id: str
    total_records: int
    expected_duplicates: int  # records with expected_duplicate=True (excluding first)
    detected_duplicates: int  # records correctly flagged as duplicate
    false_negatives: int      # expected duplicates missed
    false_positives: int      # non-duplicates flagged as duplicate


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
            text = data.get('text', '')
            if not text:
                continue  # Skip empty records
            records.append(TestRecord(
                id=data['id'],
                text=text,
                category=data.get('category', ''),
                group=data.get('group', ''),
                expected_duplicate=data.get('expected_duplicate', False),
            ))
    return records


# =============================================================================
# EVALUATION LOGIC
# =============================================================================

def evaluate_preset(
    preset_name: str,
    config: CascadeDeduplicationConfig,
    records: List[TestRecord],
) -> Dict[str, Any]:
    """
    Run evaluation for a single preset.

    The cascade processes all records as a batch (pairwise deduplication).
    We measure:
      - TP: record has expected_duplicate=True AND is_duplicate=True
      - FP: record has expected_duplicate=False AND is_duplicate=True
      - FN: record has expected_duplicate=True AND is_duplicate=False
      - TN: record has expected_duplicate=False AND is_duplicate=False

    Note: The FIRST record in each group is expected_duplicate=True but should
    NOT be flagged (it's the original). We handle this by checking if the cascade
    considers it a duplicate — the first occurrence should be is_duplicate=False.
    """
    print(f"  Running {preset_name} ({len(records)} records)...")

    # Prepare batch input
    batch_input = [(r.id, r.text) for r in records]
    record_map = {r.id: r for r in records}

    # Time the full batch
    start_time = time.perf_counter()
    detector = CascadeDeduplicator(config)
    init_time_ms = (time.perf_counter() - start_time) * 1000

    # Time batch processing
    batch_start = time.perf_counter()
    result = detector.process_batch(batch_input, reset_index=True)
    batch_time_ms = (time.perf_counter() - batch_start) * 1000
    total_time_ms = (time.perf_counter() - start_time) * 1000

    # Build group-level ground truth
    groups = defaultdict(list)
    for r in records:
        groups[r.group].append(r)

    # Compute metrics
    tp = fp = fn = tn = 0
    category_metrics = defaultdict(lambda: {'tp': 0, 'fp': 0, 'fn': 0, 'tn': 0, 'total': 0})
    group_results = {}
    stage_resolutions = result.result.stats.get('stage_resolutions', {})

    # Build lookup of which records were flagged as duplicates
    flagged_as_dup = set(result.removed_ids)

    for r in records:
        cat = r.category
        is_flagged = r.id in flagged_as_dup

        if r.expected_duplicate and is_flagged:
            tp += 1
            category_metrics[cat]['tp'] += 1
        elif r.expected_duplicate and not is_flagged:
            fn += 1
            category_metrics[cat]['fn'] += 1
        elif not r.expected_duplicate and is_flagged:
            fp += 1
            category_metrics[cat]['fp'] += 1
        else:  # not expected, not flagged
            tn += 1
            category_metrics[cat]['tn'] += 1
        category_metrics[cat]['total'] += 1

    # Compute aggregate metrics
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    # Stage contribution
    stage_counts = defaultdict(int)
    for rid, stage in stage_resolutions.items():
        stage_counts[stage] += 1

    # Per-group analysis
    for group_id, group_records in groups.items():
        g_expected_dups = sum(1 for r in group_records if r.expected_duplicate)
        g_detected = sum(1 for r in group_records if r.id in flagged_as_dup)
        g_fps = sum(1 for r in group_records if not r.expected_duplicate and r.id in flagged_as_dup)
        # First record in a group with expected_duplicate=True is the "original"
        # Remaining expected_duplicate=True records are the ones we want to catch
        # But the cascade decides which is original based on order
        group_results[group_id] = {
            'total': len(group_records),
            'expected_dups': g_expected_dups,
            'detected': g_detected,
            'false_positives': g_fps,
        }

    # Speed metrics (batch level)
    n = len(records)
    mean_per_record_ms = batch_time_ms / n if n > 0 else 0
    throughput = n / (batch_time_ms / 1000) if batch_time_ms > 0 else 0

    cascade_stats = detector.get_stats()

    return {
        'preset': preset_name,
        'records': n,
        'metrics': {
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn,
            'precision': precision, 'recall': recall, 'f1': f1,
            'accuracy': (tp + tn) / (tp + fp + fn + tn) if (tp + fp + fn + tn) > 0 else 0,
        },
        'category_metrics': {k: dict(v) for k, v in category_metrics.items()},
        'stage_counts': dict(stage_counts),
        'cascade_stats': cascade_stats,
        'speed': {
            'init_ms': init_time_ms,
            'batch_total_ms': batch_time_ms,
            'total_ms': total_time_ms,
            'mean_per_record_ms': mean_per_record_ms,
            'throughput_rps': throughput,
        },
        'result_summary': {
            'total_records': result.result.total_records,
            'unique_records': result.result.unique_records,
            'duplicate_records': result.result.duplicate_records,
            'duplicate_rate': result.result.duplicate_rate,
            'kept_ids_count': len(result.kept_ids),
            'removed_ids_count': len(result.removed_ids),
        },
        'group_results': group_results,
    }


def evaluate_per_record_speed(
    preset_name: str,
    config: CascadeDeduplicationConfig,
    records: List[TestRecord],
) -> Dict[str, Any]:
    """
    Measure per-record processing speed by running small groups
    through the cascade to get realistic timing without batch amortization.
    """
    print(f"  Measuring per-record speed for {preset_name}...")

    # Process each group independently to measure realistic per-group timing
    groups = defaultdict(list)
    for r in records:
        groups[r.group].append(r)

    # Create detector once, reuse across groups
    detector = CascadeDeduplicator(config)

    group_timings = []
    for group_id, group_records in groups.items():
        batch = [(r.id, r.text) for r in group_records]

        t0 = time.perf_counter()
        result = detector.process_batch(batch, reset_index=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000

        per_record_ms = elapsed_ms / len(group_records) if group_records else 0
        group_timings.append({
            'group_id': group_id,
            'records': len(group_records),
            'total_ms': elapsed_ms,
            'per_record_ms': per_record_ms,
            'category': group_records[0].category,
            'avg_text_len': sum(len(r.text) for r in group_records) / len(group_records),
        })

    # Aggregate timing stats
    all_per_record = [g['per_record_ms'] for g in group_timings]
    all_per_record_sorted = sorted(all_per_record)
    n = len(all_per_record_sorted)

    # By category
    cat_timings = defaultdict(list)
    for g in group_timings:
        cat_timings[g['category']].append(g['per_record_ms'])

    # Short vs long text analysis
    short_groups = [g for g in group_timings if g['avg_text_len'] < 200]
    long_groups = [g for g in group_timings if g['avg_text_len'] >= 200]

    def timing_stats(ms_list):
        if not ms_list:
            return {'count': 0, 'mean': 0, 'p50': 0, 'p95': 0, 'p99': 0, 'min': 0, 'max': 0}
        ms_sorted = sorted(ms_list)
        nn = len(ms_sorted)
        return {
            'count': nn,
            'mean': sum(ms_sorted) / nn,
            'p50': ms_sorted[nn // 2],
            'p95': ms_sorted[int(nn * 0.95)],
            'p99': ms_sorted[int(nn * 0.99)],
            'min': ms_sorted[0],
            'max': ms_sorted[-1],
        }

    total_ms = sum(g['total_ms'] for g in group_timings)
    total_records = sum(g['records'] for g in group_timings)

    return {
        'preset': preset_name,
        'overall': timing_stats(all_per_record),
        'total_processing_ms': total_ms,
        'total_records': total_records,
        'throughput_rps': total_records / (total_ms / 1000) if total_ms > 0 else 0,
        'by_category': {
            cat: timing_stats(ms_list) for cat, ms_list in cat_timings.items()
        },
        'short_text': timing_stats([g['per_record_ms'] for g in short_groups]),
        'long_text': timing_stats([g['per_record_ms'] for g in long_groups]),
        'text_length_penalty': (
            (sum(g['per_record_ms'] for g in long_groups) / len(long_groups)) /
            (sum(g['per_record_ms'] for g in short_groups) / len(short_groups))
            if short_groups and long_groups else 0
        ),
        'group_timings': group_timings,
    }


# =============================================================================
# PRESET CONFIGURATIONS
# =============================================================================

def get_presets() -> Dict[str, CascadeDeduplicationConfig]:
    """Get the three evaluation presets matching Phase 1 spec."""
    return {
        'DC1-Balanced': CascadeDeduplicationConfig(
            exact_enabled=True,
            fuzzy_enabled=True,
            semantic_enabled=True,
            skip_fuzzy_if_exact_clean=True,
            skip_semantic_if_fuzzy_confident=True,
            fuzzy_confidence_threshold=0.95,
        ),
        'DC2-Thorough': CascadeDeduplicationConfig(
            exact_enabled=True,
            fuzzy_enabled=True,
            semantic_enabled=True,
            skip_fuzzy_if_exact_clean=False,
            skip_semantic_if_fuzzy_confident=False,
        ),
        'DC3-Fast': CascadeDeduplicationConfig(
            exact_enabled=True,
            fuzzy_enabled=True,
            semantic_enabled=False,  # No semantic stage
            skip_fuzzy_if_exact_clean=False,
            skip_semantic_if_fuzzy_confident=False,
        ),
    }


# =============================================================================
# PRINTING UTILITIES
# =============================================================================

def print_section(title: str):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}")


def compute_cat_f1(cat_metrics: Dict) -> Dict[str, float]:
    """Compute precision, recall, F1 for a category."""
    tp = cat_metrics.get('tp', 0)
    fp = cat_metrics.get('fp', 0)
    fn = cat_metrics.get('fn', 0)
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {'precision': p, 'recall': r, 'f1': f1}


# =============================================================================
# MAIN EXECUTION
# =============================================================================

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_path = os.path.join(base_dir, 'testing_data', 'curated__deduplication_test_cases_500.jsonl')

    # =========================================================================
    # LOAD DATASET
    # =========================================================================
    print_section("PHASE 1 EVALUATION: DEDUPLICATION CASCADE (DC1-DC3)")

    print("\n  Loading dataset...")
    records = load_dataset(data_path)
    print(f"  Records: {len(records)}")

    # Dataset stats
    cats = defaultdict(int)
    for r in records:
        cats[r.category] += 1
    print(f"  Categories: {dict(cats)}")

    groups = defaultdict(list)
    for r in records:
        groups[r.group].append(r)
    print(f"  Groups: {len(groups)}")

    expected_dups = sum(1 for r in records if r.expected_duplicate)
    expected_unique = sum(1 for r in records if not r.expected_duplicate)
    print(f"  Expected duplicates: {expected_dups}")
    print(f"  Expected unique: {expected_unique}")

    presets = get_presets()
    all_results = {}
    all_speed = {}

    # =========================================================================
    # RUN EVALUATION FOR EACH PRESET
    # =========================================================================
    for name, config in presets.items():
        print_section(f"PRESET: {name}")

        result = evaluate_preset(name, config, records)
        all_results[name] = result

        m = result['metrics']
        s = result['speed']

        print(f"\n  --- {name} Results ---")
        print(f"  Precision:  {m['precision']:.3f}")
        print(f"  Recall:     {m['recall']:.3f}")
        print(f"  F1:         {m['f1']:.3f}")
        print(f"  Accuracy:   {m['accuracy']:.3f}")
        print(f"  TP={m['tp']}  FP={m['fp']}  FN={m['fn']}  TN={m['tn']}")
        print(f"\n  Cascade Result:")
        print(f"    Total: {result['result_summary']['total_records']}")
        print(f"    Unique: {result['result_summary']['unique_records']}")
        print(f"    Duplicates: {result['result_summary']['duplicate_records']}")
        print(f"    Duplicate rate: {result['result_summary']['duplicate_rate']:.1%}")

        # Stage contribution
        if result['stage_counts']:
            print(f"\n  Stage Contribution:")
            for stage, count in sorted(result['stage_counts'].items()):
                print(f"    {stage}: {count} records")

        # Speed
        print(f"\n  Speed (batch):")
        print(f"    Init: {s['init_ms']:.1f} ms")
        print(f"    Batch total: {s['batch_total_ms']:.1f} ms")
        print(f"    Mean per record: {s['mean_per_record_ms']:.2f} ms")
        print(f"    Throughput: {s['throughput_rps']:.0f} rec/s")

        # Per-category breakdown
        print(f"\n  Per-Category Breakdown:")
        print(f"  {'Category':<25} {'TP':>5} {'FP':>5} {'FN':>5} {'TN':>5} {'Prec':>7} {'Rec':>7} {'F1':>7}")
        print(f"  {'-'*72}")
        for cat in sorted(result['category_metrics'].keys()):
            cm = result['category_metrics'][cat]
            cf = compute_cat_f1(cm)
            print(f"  {cat:<25} {cm['tp']:>5} {cm['fp']:>5} {cm['fn']:>5} {cm['tn']:>5} "
                  f"{cf['precision']:>7.3f} {cf['recall']:>7.3f} {cf['f1']:>7.3f}")

    # =========================================================================
    # PER-RECORD SPEED ANALYSIS
    # =========================================================================
    print_section("PER-GROUP SPEED ANALYSIS")

    for name, config in presets.items():
        speed_result = evaluate_per_record_speed(name, config, records)
        all_speed[name] = speed_result

        o = speed_result['overall']
        print(f"\n  --- {name} ---")
        print(f"  Per-record (group-level):")
        print(f"    Mean:  {o['mean']:.2f} ms")
        print(f"    P50:   {o['p50']:.2f} ms")
        print(f"    P95:   {o['p95']:.2f} ms")
        print(f"    P99:   {o['p99']:.2f} ms")
        print(f"    Min:   {o['min']:.2f} ms")
        print(f"    Max:   {o['max']:.2f} ms")
        print(f"  Total processing: {speed_result['total_processing_ms']:.1f} ms")
        print(f"  Throughput: {speed_result['throughput_rps']:.0f} rec/s")

        if speed_result['text_length_penalty'] > 0:
            print(f"  Text length penalty (long/short): {speed_result['text_length_penalty']:.2f}x")

        print(f"\n  By Category:")
        print(f"  {'Category':<25} {'Count':>6} {'Mean ms':>10} {'P50 ms':>10} {'P95 ms':>10}")
        print(f"  {'-'*65}")
        for cat in sorted(speed_result['by_category'].keys()):
            cs = speed_result['by_category'][cat]
            print(f"  {cat:<25} {cs['count']:>6} {cs['mean']:>10.2f} {cs['p50']:>10.2f} {cs['p95']:>10.2f}")

    # =========================================================================
    # COMBINED COMPARISON TABLE
    # =========================================================================
    print_section("COMBINED COMPARISON: DC1 vs DC2 vs DC3")

    print(f"\n  {'Preset':<15} {'Prec':>7} {'Rec':>7} {'F1':>7} {'TP':>5} {'FP':>5} {'FN':>5} "
          f"{'Batch ms':>10} {'Mean ms':>10} {'Throughput':>12}")
    print(f"  {'-'*95}")

    for name in presets:
        r = all_results[name]
        m = r['metrics']
        s = r['speed']
        sp = all_speed[name]
        print(f"  {name:<15} {m['precision']:>7.3f} {m['recall']:>7.3f} {m['f1']:>7.3f} "
              f"{m['tp']:>5} {m['fp']:>5} {m['fn']:>5} "
              f"{s['batch_total_ms']:>10.1f} {sp['overall']['mean']:>10.2f} "
              f"{sp['throughput_rps']:>10.0f} rec/s")

    # =========================================================================
    # SPEED COMPARISON TABLE (matching Phase 2 format)
    # =========================================================================
    print_section("SPEED BENCHMARKS")

    print(f"\n  Latency Distribution by Preset:")
    print(f"  {'Preset':<15} {'Mean':>10} {'P50':>10} {'P95':>10} {'P99':>10} {'Throughput':>12}")
    print(f"  {'-'*72}")
    for name in presets:
        sp = all_speed[name]
        o = sp['overall']
        print(f"  {name:<15} {o['mean']:>8.2f}ms {o['p50']:>8.2f}ms "
              f"{o['p95']:>8.2f}ms {o['p99']:>8.2f}ms {sp['throughput_rps']:>10.0f} rec/s")

    # Text length comparison
    print(f"\n  Text Length Speed Comparison:")
    print(f"  {'Preset':<15} {'Short Mean':>12} {'Long Mean':>12} {'Penalty':>10}")
    print(f"  {'-'*55}")
    for name in presets:
        sp = all_speed[name]
        short_mean = sp['short_text']['mean'] if sp['short_text']['count'] > 0 else 0
        long_mean = sp['long_text']['mean'] if sp['long_text']['count'] > 0 else 0
        penalty = sp['text_length_penalty']
        print(f"  {name:<15} {short_mean:>10.2f}ms {long_mean:>10.2f}ms {penalty:>8.2f}x")

    # =========================================================================
    # EARLY EXIT / GATING ANALYSIS
    # =========================================================================
    print_section("GATING / EARLY EXIT ANALYSIS")

    for name in presets:
        r = all_results[name]
        cs = r['cascade_stats']
        print(f"\n  --- {name} ---")
        print(f"  Stage 2 skipped: {cs.get('stage2_skipped', 'N/A')}")
        print(f"  Stage 3 skipped: {cs.get('stage3_skipped', 'N/A')}")
        print(f"  Stage 1 (exact) duplicates: {cs.get('stage1_exact_duplicates', 0)}")
        print(f"  Stage 2 (fuzzy) duplicates: {cs.get('stage2_fuzzy_duplicates', 0)}")
        print(f"  Stage 3 (semantic) duplicates: {cs.get('stage3_semantic_duplicates', 0)}")

    # =========================================================================
    # SAVE RESULTS JSON
    # =========================================================================
    results_path = os.path.join(base_dir, 'docs', 'phase1_results.json')

    save_data = {
        'evaluation': 'Phase 1 - Deduplication Cascade',
        'dataset': 'curated__deduplication_test_cases_500.jsonl',
        'records_processed': len(records),
    }

    for name in presets:
        r = all_results[name]
        sp = all_speed[name]
        save_data[name] = {
            'metrics': r['metrics'],
            'category_metrics': r['category_metrics'],
            'stage_counts': r['stage_counts'],
            'cascade_stats': r['cascade_stats'],
            'speed_batch': r['speed'],
            'speed_per_record': {
                'overall': sp['overall'],
                'throughput_rps': sp['throughput_rps'],
                'by_category': sp['by_category'],
                'short_text': sp['short_text'],
                'long_text': sp['long_text'],
                'text_length_penalty': sp['text_length_penalty'],
            },
            'result_summary': r['result_summary'],
        }

    with open(results_path, 'w') as f:
        json.dump(save_data, f, indent=2, default=str)
    print(f"\n  Results saved to {results_path}")

    print(f"\n{'='*70}")
    print(f"  PHASE 1 EVALUATION COMPLETE")
    print(f"{'='*70}")

    return all_results, all_speed


if __name__ == '__main__':
    all_results, all_speed = main()
