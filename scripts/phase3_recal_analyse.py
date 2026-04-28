#!/usr/bin/env python3
"""Post-hoc analysis of phase3_recalibrated.json.

Adds:
  * Jigsaw-native F1-optimal threshold (the score distribution is different
    from curated, so the curated-calibrated threshold is not optimal there).
  * Metrics at the deployed ``min_confidence`` with the *new* weighted voting,
    to isolate the voting-rework effect from the threshold-recalibration effect.
"""

from __future__ import annotations

import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3_recalibrated_eval import (  # noqa: E402
    metrics_at, mcc, roc_auc, sweep_threshold, confusion,
)

IN = os.path.join(HERE, "..", "docs", "phase3_recalibrated.json")
OUT = os.path.join(HERE, "..", "docs", "phase3_recalibrated_analysis.json")


def analyse(preds, threshold):
    y_true = [p["y"] for p in preds]
    y_score = [p["score"] for p in preds]
    m = metrics_at(y_true, y_score, threshold)
    m["roc_auc"] = roc_auc(y_true, y_score)
    return m


def main():
    with open(IN) as f:
        data = json.load(f)

    report = {}
    for name, block in data["presets"].items():
        deployed_thr = block["deployed_threshold"]
        cur_thr = block["calibrated_threshold"]
        cur_preds = block["curated_predictions"]
        jig_preds = block["jigsaw_predictions"]

        # Jigsaw-native F1-optimal threshold
        y = [p["y"] for p in jig_preds]
        s = [p["score"] for p in jig_preds]
        jig_best = sweep_threshold(y, s)
        jig_thr = jig_best["threshold"]

        report[name] = {
            "voting": block["voting"],
            "thresholds": {
                "deployed_min_confidence": deployed_thr,
                "calibrated_on_curated": cur_thr,
                "calibrated_on_jigsaw": jig_thr,
            },
            "curated": {
                "at_deployed": analyse(cur_preds, deployed_thr),
                "at_curated_calibrated": analyse(cur_preds, cur_thr),
            },
            "jigsaw": {
                "at_deployed": analyse(jig_preds, deployed_thr),
                "at_curated_calibrated": analyse(jig_preds, cur_thr),
                "at_jigsaw_calibrated": analyse(jig_preds, jig_thr),
            },
            "n_curated": len(cur_preds),
            "n_jigsaw": len(jig_preds),
        }

    with open(OUT, "w") as f:
        json.dump(report, f, indent=2)

    for name, r in report.items():
        print(f"\n=== {name} ===")
        thr = r["thresholds"]
        print(f"  thresholds: deployed={thr['deployed_min_confidence']:.3f} "
              f"curated-cal={thr['calibrated_on_curated']:.4f} "
              f"jigsaw-cal={thr['calibrated_on_jigsaw']:.4f}")
        def row(label, m):
            print(f"  {label:<26} P={m['precision']:.3f} R={m['recall']:.3f} "
                  f"F1={m['f1']:.3f} Acc={m['accuracy']:.3f} "
                  f"MCC={m['mcc']:.3f} AUC={m['roc_auc']:.3f}")
        row("curated @ deployed",        r["curated"]["at_deployed"])
        row("curated @ curated-cal",     r["curated"]["at_curated_calibrated"])
        row("jigsaw  @ deployed",        r["jigsaw"]["at_deployed"])
        row("jigsaw  @ curated-cal",     r["jigsaw"]["at_curated_calibrated"])
        row("jigsaw  @ jigsaw-cal",      r["jigsaw"]["at_jigsaw_calibrated"])
    print(f"\n[wrote] {OUT}")


if __name__ == "__main__":
    main()
