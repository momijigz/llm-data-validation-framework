#!/usr/bin/env python3
"""Per-category and per-level metrics at the calibrated threshold."""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from phase3_recalibrated_eval import confusion, mcc  # noqa: E402

IN = os.path.join(HERE, "..", "docs", "phase3_recalibrated.json")
OUT = os.path.join(HERE, "..", "docs", "phase3_recalibrated_percat.json")


def row(tp, fp, fn, tn):
    total = tp + fp + fn + tn
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": total,
        "precision": p, "recall": r, "f1": f1,
        "accuracy": (tp + tn) / total if total else 0.0,
        "mcc": mcc(tp, fp, fn, tn),
    }


def group_metrics(preds, threshold, key):
    groups = defaultdict(lambda: [0, 0, 0, 0])  # tp,fp,fn,tn
    for p in preds:
        pred = 1 if p["score"] >= threshold else 0
        y = p["y"]
        g = p[key]
        if y == 1 and pred == 1:
            groups[g][0] += 1
        elif y == 0 and pred == 1:
            groups[g][1] += 1
        elif y == 1 and pred == 0:
            groups[g][2] += 1
        else:
            groups[g][3] += 1
    return {g: row(*v) for g, v in sorted(groups.items())}


def main():
    with open(IN) as f:
        data = json.load(f)

    out = {}
    for name, block in data["presets"].items():
        thr_cur = block["calibrated_threshold"]
        cur_preds = block["curated_predictions"]
        out[name] = {
            "calibrated_threshold_curated": thr_cur,
            "curated": {
                "by_category": group_metrics(cur_preds, thr_cur, "category"),
                "by_level":    group_metrics(cur_preds, thr_cur, "level"),
            },
        }

    with open(OUT, "w") as f:
        json.dump(out, f, indent=2)

    for name, r in out.items():
        print(f"\n=== {name} (curated, thr={r['calibrated_threshold_curated']:.4f}) ===")
        print("  by_category:")
        for cat, m in r["curated"]["by_category"].items():
            print(f"    {cat:<22} TP={m['tp']:>3} FP={m['fp']:>3} FN={m['fn']:>3} "
                  f"TN={m['tn']:>3} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
        print("  by_level:")
        for lvl, m in r["curated"]["by_level"].items():
            print(f"    {lvl:<8} n={m['n']:>4} TP={m['tp']:>3} FP={m['fp']:>3} "
                  f"FN={m['fn']:>3} TN={m['tn']:>3} P={m['precision']:.3f} "
                  f"R={m['recall']:.3f} F1={m['f1']:.3f}")
    print(f"\n[wrote] {OUT}")


if __name__ == "__main__":
    main()
