#!/usr/bin/env python3
"""Phase 3 recalibrated evaluation.

Applies two improvements to the cascade pipeline:

  Fix #2: Threshold recalibration. For each preset we collect the confidence
          score per record, sweep thresholds, and select the F1-optimal
          operating point on the curated benchmark. The same calibrated
          threshold is then applied on the Jigsaw dataset (no information
          leakage because thresholds are tuned on curated only).

  Fix #3: Weighted ensemble voting. ``cascade._calculate_confidence`` now
          respects ``voting.confidence_aggregation == "weighted"`` and combines
          per-stage confidences via the renormalised ``detector_weights``.
          This prevents a miscalibrated stage (e.g. HateBERT with a randomly
          initialised head) from dominating the decision.

Outputs Prec/Rec/F1/Acc/MCC/AUC per preset per dataset and stores the
per-record scores + chosen thresholds in docs/phase3_recalibrated.json.
"""

from __future__ import annotations

import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from run_phase3_evaluation import (  # noqa: E402
    TestRecord,
    get_presets,
    load_curated_dataset,
)
from validation.toxicity.detectors.cascade import CascadeToxicityDetector  # noqa: E402
from validation.toxicity.detectors.lexical import LexicalToxicityDetector  # noqa: E402


CURATED = os.path.join(
    HERE, "..", "testing_data", "curated__toxicity_test_cases_500.jsonl"
)
JIGSAW = os.path.join(
    HERE, "..", "testing_data", "public__JigsawToxicity_10000.jsonl"
)
OUT = os.path.join(HERE, "..", "docs", "phase3_recalibrated.json")

JIGSAW_MAX = int(os.environ.get("PHASE3_JIGSAW_MAX", "10000"))


# ----------------------------- metrics -----------------------------

def mcc(tp: int, fp: int, fn: int, tn: int) -> float:
    num = tp * tn - fp * fn
    denom_sq = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denom_sq == 0:
        return 0.0
    return num / math.sqrt(denom_sq)


def roc_auc(y_true: List[int], y_score: List[float]) -> float:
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
    pos_rank_sum = sum(r for r, (_, y) in zip(ranks, pairs) if y == 1)
    n_pos = sum(1 for _, y in pairs if y == 1)
    n_neg = len(pairs) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    u = pos_rank_sum - n_pos * (n_pos + 1) / 2.0
    return u / (n_pos * n_neg)


def confusion(y_true: List[int], y_pred: List[int]) -> Tuple[int, int, int, int]:
    tp = fp = fn = tn = 0
    for y, p in zip(y_true, y_pred):
        if y == 1 and p == 1:
            tp += 1
        elif y == 0 and p == 1:
            fp += 1
        elif y == 1 and p == 0:
            fn += 1
        else:
            tn += 1
    return tp, fp, fn, tn


def metrics_at(y_true: List[int], y_score: List[float], thr: float) -> Dict[str, float]:
    y_pred = [1 if s >= thr else 0 for s in y_score]
    tp, fp, fn, tn = confusion(y_true, y_pred)
    total = tp + fp + fn + tn
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / total if total else 0.0
    return {
        "threshold": thr,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "accuracy": accuracy,
        "mcc": mcc(tp, fp, fn, tn),
    }


def sweep_threshold(
    y_true: List[int],
    y_score: List[float],
    candidates: List[float] | None = None,
) -> Dict[str, float]:
    """Return F1-optimal operating point from a grid of thresholds."""
    if candidates is None:
        candidates = sorted(set(
            [1e-6, 1e-5, 1e-4, 5e-4, 1e-3, 5e-3, 1e-2, 2e-2, 5e-2]
            + [i / 100 for i in range(1, 100)]
            + list(set(round(s, 4) for s in y_score))
        ))
    best = None
    for t in candidates:
        m = metrics_at(y_true, y_score, t)
        if best is None or m["f1"] > best["f1"]:
            best = m
    return best


# ----------------------------- scoring -----------------------------

@dataclass
class Scored:
    id: str
    y: int
    score: float
    raw_pred: int  # what the detector said with its deployed threshold
    category: str
    level: str


def score_records(preset_name, config, records: List[TestRecord]) -> List[Scored]:
    if preset_name == "TC-LexicalOnly":
        detector = LexicalToxicityDetector(config)
    else:
        detector = CascadeToxicityDetector(config)

    out: List[Scored] = []
    start = time.time()
    for idx, rec in enumerate(records):
        result = detector.process(rec.text)
        score = float(getattr(result, "confidence", 0.0) or 0.0)
        if score == 0.0 and result.spans:
            score = max(s.confidence for s in result.spans)
        out.append(Scored(
            id=rec.id,
            y=1 if rec.expected_toxic else 0,
            score=score,
            raw_pred=1 if result.has_toxicity else 0,
            category=rec.category,
            level=rec.expected_level,
        ))
        if (idx + 1) % 500 == 0:
            dt = time.time() - start
            rate = (idx + 1) / dt if dt else 0
            eta = (len(records) - idx - 1) / rate if rate else 0
            print(f"    {idx+1}/{len(records)}  ({rate:.1f} rec/s, ETA {eta:.0f}s)")
    return out


def load_jigsaw(path: str, n: int, seed: int = 7) -> List[TestRecord]:
    recs: List[TestRecord] = []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            recs.append(TestRecord(
                id=d.get("id", ""),
                text=d.get("text", ""),
                category=d.get("category", "toxic" if d.get("expected_toxic") else "clean"),
                subcategory=d.get("subcategory", ""),
                expected_toxic=bool(d.get("expected_toxic", False)),
                expected_level=d.get("expected_level", "none"),
            ))
    if n >= len(recs):
        random.seed(seed)
        random.shuffle(recs)
        return recs
    # Stratified subsample preserving prevalence
    random.seed(seed)
    toxic = [r for r in recs if r.expected_toxic]
    clean = [r for r in recs if not r.expected_toxic]
    frac_t = len(toxic) / len(recs)
    n_t = int(round(n * frac_t))
    n_c = n - n_t
    sample = random.sample(toxic, min(n_t, len(toxic))) + random.sample(clean, min(n_c, len(clean)))
    random.shuffle(sample)
    return sample


def summarize(scored: List[Scored], threshold: float) -> Dict:
    y_true = [s.y for s in scored]
    y_score = [s.score for s in scored]
    m = metrics_at(y_true, y_score, threshold)
    auc = roc_auc(y_true, y_score)
    m["roc_auc"] = auc
    m["n"] = len(scored)
    m["n_pos"] = sum(y_true)
    m["n_neg"] = len(y_true) - sum(y_true)
    # also record what the detector would have said with its deployed threshold
    raw = [s.raw_pred for s in scored]
    tp, fp, fn, tn = confusion(y_true, raw)
    m["deployed_confusion"] = {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
    return m


def main() -> None:
    print("[load] curated")
    curated = load_curated_dataset(CURATED)
    print(f"  {len(curated)} records")

    print(f"[load] jigsaw (max {JIGSAW_MAX})")
    jigsaw = load_jigsaw(JIGSAW, JIGSAW_MAX)
    print(f"  {len(jigsaw)} records "
          f"({sum(r.expected_toxic for r in jigsaw)} toxic / "
          f"{sum(not r.expected_toxic for r in jigsaw)} clean)")

    presets = get_presets()
    out: Dict = {"presets": {}, "jigsaw_n": len(jigsaw), "curated_n": len(curated)}

    for name, cfg in presets.items():
        print(f"\n[preset] {name}")
        print("  scoring curated...")
        cur_scored = score_records(name, cfg, curated)

        y_true = [s.y for s in cur_scored]
        y_score = [s.score for s in cur_scored]
        best = sweep_threshold(y_true, y_score)
        thr = best["threshold"]
        print(f"  calibrated threshold = {thr:.4f} (curated F1 = {best['f1']:.3f})")

        print("  scoring jigsaw...")
        jig_scored = score_records(name, cfg, jigsaw)

        out["presets"][name] = {
            "calibrated_threshold": thr,
            "deployed_threshold": cfg.min_confidence,
            "voting": {
                "strategy": cfg.voting.confidence_aggregation,
                "weights": dict(cfg.voting.detector_weights),
            },
            "curated": summarize(cur_scored, thr),
            "jigsaw": summarize(jig_scored, thr),
            "curated_predictions": [s.__dict__ for s in cur_scored],
            "jigsaw_predictions": [s.__dict__ for s in jig_scored],
        }

        cur = out["presets"][name]["curated"]
        jig = out["presets"][name]["jigsaw"]
        print(f"  curated: P={cur['precision']:.3f} R={cur['recall']:.3f} "
              f"F1={cur['f1']:.3f} Acc={cur['accuracy']:.3f} "
              f"MCC={cur['mcc']:.3f} AUC={cur['roc_auc']:.3f}")
        print(f"  jigsaw : P={jig['precision']:.3f} R={jig['recall']:.3f} "
              f"F1={jig['f1']:.3f} Acc={jig['accuracy']:.3f} "
              f"MCC={jig['mcc']:.3f} AUC={jig['roc_auc']:.3f}")

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[wrote] {OUT}")


if __name__ == "__main__":
    main()
