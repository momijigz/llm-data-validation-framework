#!/usr/bin/env python3
"""Collect per-record toxicity confidence scores and compute MCC + ROC AUC
for the three phase-3 presets (TC-Balanced, TC-Full, TC-LexicalOnly)."""

import json
import math
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run_phase3_evaluation import get_presets, load_curated_dataset
from validation.toxicity.detectors.cascade import CascadeToxicityDetector
from validation.toxicity.detectors.lexical import LexicalToxicityDetector


DATA_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "testing_data",
    "curated__toxicity_test_cases_500.jsonl",
)
OUT_PATH = os.path.join(
    os.path.dirname(__file__), "..", "docs", "phase3_mcc_auc.json"
)


def mcc(tp: int, fp: int, fn: int, tn: int) -> float:
    num = tp * tn - fp * fn
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq == 0:
        return 0.0
    return num / math.sqrt(denom_sq)


def roc_auc(y_true, y_score):
    """Compute ROC AUC via the Mann-Whitney U formulation (handles ties)."""
    pairs = sorted(zip(y_score, y_true), key=lambda x: x[0])
    ranks = [0.0] * len(pairs)
    i = 0
    while i < len(pairs):
        j = i
        while j + 1 < len(pairs) and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1
    pos_rank_sum = sum(ranks[k] for k, (_, y) in enumerate(pairs) if y == 1)
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def run_preset(preset_name, config, records):
    print(f"[run] {preset_name} on {len(records)} records")
    if preset_name == "TC-LexicalOnly":
        detector = LexicalToxicityDetector(config)
    else:
        detector = CascadeToxicityDetector(config)

    scores = []
    y_true = []
    predictions = []
    tp = fp = fn = tn = 0

    for idx, rec in enumerate(records):
        result = detector.process(rec.text)
        y = 1 if rec.expected_toxic else 0
        # Confidence score used for AUC ranking
        score = float(getattr(result, "confidence", 0.0) or 0.0)
        # If the model fires but confidence attribute is 0, fall back to the max span confidence
        if score == 0.0 and result.spans:
            score = max(s.confidence for s in result.spans)
        pred = 1 if result.has_toxicity else 0

        y_true.append(y)
        scores.append(score)
        predictions.append({"id": rec.id, "y": y, "score": score, "pred": pred,
                            "category": rec.category, "level": rec.expected_level})
        if y == 1 and pred == 1:
            tp += 1
        elif y == 1 and pred == 0:
            fn += 1
        elif y == 0 and pred == 1:
            fp += 1
        else:
            tn += 1

        if (idx + 1) % 100 == 0:
            print(f"    {idx+1}/{len(records)}")

    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0

    # Balanced accuracy / single-threshold AUC proxy
    tpr = recall
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    bal_acc = (tpr + tnr) / 2.0

    auc = roc_auc(y_true, scores)
    mcc_val = mcc(tp, fp, fn, tn)

    return {
        "preset": preset_name,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "balanced_accuracy": bal_acc,
        "mcc": mcc_val,
        "roc_auc": auc,
        "predictions": predictions,
    }


def main():
    records = load_curated_dataset(DATA_PATH)
    print(f"Loaded {len(records)} records")

    presets = get_presets()
    results = {}
    for name, cfg in presets.items():
        try:
            results[name] = run_preset(name, cfg, records)
        except Exception as e:  # pragma: no cover
            print(f"[error] {name}: {e}")
            raise

    # Strip predictions from summary before printing
    summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "predictions"}
        for k, v in results.items()
    }
    print(json.dumps(summary, indent=2))

    with open(OUT_PATH, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[wrote] {OUT_PATH}")


if __name__ == "__main__":
    main()
