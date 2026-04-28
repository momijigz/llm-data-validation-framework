#!/usr/bin/env python3
"""Evaluate unitary/toxic-bert *in isolation* on curated + Jigsaw.

Bypasses the cascade entirely: instantiate only HateBERTToxicityDetector
and use its per-record aggregated confidence. Compare against the
TC-Full (Fix 1+2+3+4) numbers recorded in docs/phase3_recalibrated.json
to determine whether the cascade ensemble around toxic-bert is helping,
hurting, or neutral.

Outputs: docs/phase3_toxicbert_isolated.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from run_phase3_evaluation import TestRecord, load_curated_dataset  # noqa: E402
from phase3_recalibrated_eval import (  # noqa: E402
    load_jigsaw,
    metrics_at,
    roc_auc,
    sweep_threshold,
    confusion,
)
from validation.toxicity.config import (  # noqa: E402
    ToxicityDetectorConfig,
    HateBERTConfig,
)
from validation.toxicity.detectors.hatebert import HateBERTToxicityDetector  # noqa: E402


CURATED = os.path.join(
    HERE, "..", "testing_data", "curated__toxicity_test_cases_500.jsonl"
)
JIGSAW = os.path.join(
    HERE, "..", "testing_data", "public__JigsawToxicity_10000.jsonl"
)
OUT = os.path.join(HERE, "..", "docs", "phase3_toxicbert_isolated.json")

JIGSAW_MAX = int(os.environ.get("PHASE3_JIGSAW_MAX", "10000"))


@dataclass
class Scored:
    id: str
    y: int
    score: float
    raw_pred: int
    category: str
    level: str


def build_detector() -> HateBERTToxicityDetector:
    cfg = ToxicityDetectorConfig()
    cfg.hatebert = HateBERTConfig(
        enabled=True,
        model_name="unitary/toxic-bert",
        device="cuda",
        confidence_threshold=0.5,
        max_length=512,
    )
    return HateBERTToxicityDetector(cfg)


def score_records(detector, records: List[TestRecord]) -> List[Scored]:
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


def summarize(scored: List[Scored], threshold: float) -> Dict:
    y_true = [s.y for s in scored]
    y_score = [s.score for s in scored]
    m = metrics_at(y_true, y_score, threshold)
    m["roc_auc"] = roc_auc(y_true, y_score)
    m["n"] = len(scored)
    m["n_pos"] = sum(y_true)
    m["n_neg"] = len(y_true) - sum(y_true)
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
    n_pos = sum(r.expected_toxic for r in jigsaw)
    print(f"  {len(jigsaw)} records ({n_pos} toxic / {len(jigsaw) - n_pos} clean)")

    print("\n[init] unitary/toxic-bert on CUDA")
    detector = build_detector()
    print(f"  device: {detector._device}")

    print("\n[score] curated")
    cur_scored = score_records(detector, curated)

    print("[score] jigsaw")
    jig_scored = score_records(detector, jigsaw)

    # Threshold selection: sweep on each dataset independently
    print("\n[calibrate] curated")
    cur_best = sweep_threshold(
        [s.y for s in cur_scored], [s.score for s in cur_scored]
    )
    print(f"  curated F1-optimal t* = {cur_best['threshold']:.4f}  "
          f"F1={cur_best['f1']:.3f}")

    print("[calibrate] jigsaw")
    jig_best = sweep_threshold(
        [s.y for s in jig_scored], [s.score for s in jig_scored]
    )
    print(f"  jigsaw  F1-optimal t* = {jig_best['threshold']:.4f}  "
          f"F1={jig_best['f1']:.3f}")

    out = {
        "model": "unitary/toxic-bert",
        "mode": "isolated (no cascade)",
        "device": str(detector._device),
        "curated": {
            "n": len(cur_scored),
            "calibrated_threshold": cur_best["threshold"],
            "at_curated_threshold": summarize(cur_scored, cur_best["threshold"]),
            "at_05": summarize(cur_scored, 0.5),
            "predictions": [s.__dict__ for s in cur_scored],
        },
        "jigsaw": {
            "n": len(jig_scored),
            "calibrated_threshold": jig_best["threshold"],
            "at_jigsaw_threshold": summarize(jig_scored, jig_best["threshold"]),
            "at_curated_threshold": summarize(jig_scored, cur_best["threshold"]),
            "at_05": summarize(jig_scored, 0.5),
            "predictions": [s.__dict__ for s in jig_scored],
        },
    }

    for dset, label in [("curated", "curated"), ("jigsaw", "jigsaw")]:
        m = out[dset][f"at_{dset}_threshold"]
        print(f"\n[{label}] at native t*={out[dset]['calibrated_threshold']:.4f}: "
              f"P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} "
              f"MCC={m['mcc']:.3f} AUC={m['roc_auc']:.3f}")

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[wrote] {OUT}")


if __name__ == "__main__":
    main()
