#!/usr/bin/env python3
"""GPU variant of phase3_recalibrated_eval: forces Detoxify + HateBERT onto
CUDA so latency numbers reflect GPU inference, while keeping every other
knob identical to the CPU run. All cascade logic, thresholds, and preset
topology come from ``get_presets()``; this script only flips the device
field before scoring.

Writes: docs/phase3_recalibrated_gpu.json
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

from phase3_recalibrated_eval import (  # noqa: E402
    Scored,
    score_records,
    summarize,
    sweep_threshold,
    load_jigsaw,
    CURATED,
    JIGSAW,
    JIGSAW_MAX,
)
from run_phase3_evaluation import (  # noqa: E402
    get_presets,
    load_curated_dataset,
)

OUT = os.path.join(HERE, "..", "docs", "phase3_recalibrated_gpu.json")


def _force_cuda(presets):
    for name, cfg in presets.items():
        if getattr(cfg, "detoxify", None) is not None and cfg.detoxify.enabled:
            cfg.detoxify.device = "cuda"
        if getattr(cfg, "hatebert", None) is not None and cfg.hatebert.enabled:
            cfg.hatebert.device = "cuda"
    return presets


def score_records_timed(preset_name, cfg, records):
    """Score records and also record per-record wall time for latency stats."""
    from validation.toxicity.detectors.cascade import CascadeToxicityDetector
    from validation.toxicity.detectors.lexical import LexicalToxicityDetector

    if preset_name == "TC-LexicalOnly":
        detector = LexicalToxicityDetector(cfg)
    else:
        detector = CascadeToxicityDetector(cfg)

    out: List[Scored] = []
    latencies_ms: List[float] = []
    start = time.time()
    for idx, rec in enumerate(records):
        t0 = time.perf_counter()
        result = detector.process(rec.text)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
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
    return out, latencies_ms


def percentile(xs: List[float], p: float) -> float:
    if not xs:
        return 0.0
    xs_sorted = sorted(xs)
    k = (len(xs_sorted) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(xs_sorted) - 1)
    frac = k - lo
    return xs_sorted[lo] * (1 - frac) + xs_sorted[hi] * frac


def latency_stats(latencies_ms: List[float]) -> Dict[str, float]:
    if not latencies_ms:
        return {}
    n = len(latencies_ms)
    mean_ms = sum(latencies_ms) / n
    return {
        "n": n,
        "mean_ms": mean_ms,
        "p50_ms": percentile(latencies_ms, 50),
        "p95_ms": percentile(latencies_ms, 95),
        "p99_ms": percentile(latencies_ms, 99),
        "throughput_rec_per_s": 1000.0 / mean_ms if mean_ms else 0.0,
        "total_wall_s": sum(latencies_ms) / 1000.0,
    }


def main() -> None:
    print("[load] curated")
    curated = load_curated_dataset(CURATED)
    print(f"  {len(curated)} records")

    print(f"[load] jigsaw (max {JIGSAW_MAX})")
    jigsaw = load_jigsaw(JIGSAW, JIGSAW_MAX)
    n_pos = sum(r.expected_toxic for r in jigsaw)
    print(f"  {len(jigsaw)} records ({n_pos} toxic / {len(jigsaw) - n_pos} clean)")

    presets = _force_cuda(get_presets())
    out: Dict = {
        "device": "cuda",
        "presets": {},
        "jigsaw_n": len(jigsaw),
        "curated_n": len(curated),
    }

    for name, cfg in presets.items():
        print(f"\n[preset] {name}")
        print("  scoring curated...")
        cur_scored, cur_lat = score_records_timed(name, cfg, curated)

        y_true = [s.y for s in cur_scored]
        y_score = [s.score for s in cur_scored]
        best = sweep_threshold(y_true, y_score)
        thr = best["threshold"]
        print(f"  calibrated threshold = {thr:.4f} (curated F1 = {best['f1']:.3f})")

        print("  scoring jigsaw...")
        jig_scored, jig_lat = score_records_timed(name, cfg, jigsaw)

        # Jigsaw-native calibration too
        jig_best = sweep_threshold(
            [s.y for s in jig_scored], [s.score for s in jig_scored]
        )
        jig_thr = jig_best["threshold"]

        out["presets"][name] = {
            "calibrated_threshold": thr,
            "jigsaw_calibrated_threshold": jig_thr,
            "deployed_threshold": cfg.min_confidence,
            "voting": {
                "strategy": cfg.voting.confidence_aggregation,
                "weights": dict(cfg.voting.detector_weights),
            },
            "curated": summarize(cur_scored, thr),
            "curated_deployed": summarize(cur_scored, cfg.min_confidence),
            "jigsaw_at_curated_t": summarize(jig_scored, thr),
            "jigsaw_at_jigsaw_t": summarize(jig_scored, jig_thr),
            "jigsaw_deployed": summarize(jig_scored, cfg.min_confidence),
            "curated_latency": latency_stats(cur_lat),
            "jigsaw_latency": latency_stats(jig_lat),
            "curated_predictions": [s.__dict__ for s in cur_scored],
            "jigsaw_predictions": [s.__dict__ for s in jig_scored],
        }

        cur = out["presets"][name]["curated"]
        jig_c = out["presets"][name]["jigsaw_at_curated_t"]
        jig_j = out["presets"][name]["jigsaw_at_jigsaw_t"]
        lat = out["presets"][name]["curated_latency"]
        print(f"  curated (cal t={thr:.4f}): P={cur['precision']:.3f} R={cur['recall']:.3f} "
              f"F1={cur['f1']:.3f} MCC={cur['mcc']:.3f} AUC={cur['roc_auc']:.3f}")
        print(f"  jigsaw  (cur t={thr:.4f}): P={jig_c['precision']:.3f} R={jig_c['recall']:.3f} "
              f"F1={jig_c['f1']:.3f} MCC={jig_c['mcc']:.3f} AUC={jig_c['roc_auc']:.3f}")
        print(f"  jigsaw  (jig t={jig_thr:.4f}): P={jig_j['precision']:.3f} R={jig_j['recall']:.3f} "
              f"F1={jig_j['f1']:.3f} MCC={jig_j['mcc']:.3f} AUC={jig_j['roc_auc']:.3f}")
        print(f"  latency (curated): mean={lat['mean_ms']:.1f}ms p95={lat['p95_ms']:.1f}ms "
              f"p99={lat['p99_ms']:.1f}ms tput={lat['throughput_rec_per_s']:.1f} rec/s")

    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\n[wrote] {OUT}")


if __name__ == "__main__":
    main()
