#!/usr/bin/env python3
"""Evaluate the three phase-3 presets on a stratified Jigsaw subsample,
producing Prec/Rec/F1/Acc/MCC/ROC AUC per preset."""

import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from run_phase3_evaluation import TestRecord, get_presets
from phase3_compute_mcc_auc import mcc, roc_auc, run_preset

JIGSAW = os.path.join(
    os.path.dirname(__file__),
    "..",
    "testing_data",
    "public__JigsawToxicity_10000.jsonl",
)
OUT = os.path.join(os.path.dirname(__file__), "..", "docs", "phase3_jigsaw_mcc_auc.json")

SAMPLE_SIZE = int(os.environ.get("PHASE3_JIGSAW_SAMPLE", "2000"))


def load_jigsaw_stratified(path: str, n: int, seed: int = 7):
    toxic, clean = [], []
    with open(path) as f:
        for line in f:
            d = json.loads(line)
            rec = TestRecord(
                id=d.get("id", ""),
                text=d.get("text", ""),
                category=d.get("category", "toxic" if d.get("expected_toxic") else "clean"),
                subcategory=d.get("subcategory", ""),
                expected_toxic=bool(d.get("expected_toxic", False)),
                expected_level=d.get("expected_level", "none"),
            )
            (toxic if rec.expected_toxic else clean).append(rec)
    random.seed(seed)
    # Stratified 50/50 sample
    half = n // 2
    toxic_sample = random.sample(toxic, min(half, len(toxic)))
    clean_sample = random.sample(clean, min(n - len(toxic_sample), len(clean)))
    all_rec = toxic_sample + clean_sample
    random.shuffle(all_rec)
    return all_rec


def main():
    records = load_jigsaw_stratified(JIGSAW, SAMPLE_SIZE)
    print(f"Sampled {len(records)} Jigsaw records "
          f"({sum(r.expected_toxic for r in records)} toxic / "
          f"{sum(not r.expected_toxic for r in records)} clean)")

    presets = get_presets()
    results = {}
    for name, cfg in presets.items():
        results[name] = run_preset(name, cfg, records)

    summary = {
        k: {kk: vv for kk, vv in v.items() if kk != "predictions"}
        for k, v in results.items()
    }
    print(json.dumps(summary, indent=2))

    with open(OUT, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"[wrote] {OUT}")


if __name__ == "__main__":
    main()
