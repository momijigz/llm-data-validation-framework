#!/usr/bin/env python3
"""GPU variant of run_phase2_evaluation.

Forces spaCy transformer (`en_core_web_trf`) and ab-ai/pii_model onto CUDA so
the PC1-PC3 cascade latency numbers reflect GPU inference. Every other knob —
presets, thresholds, datasets — comes straight from ``run_phase2_evaluation``;
this script only patches the model-loading paths before the evaluator runs.

Writes: docs/phase2_results_gpu.json
"""

from __future__ import annotations

import os
import sys
import json
import logging

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)

import torch

from validation.pii.detectors import abai as abai_mod
from validation.pii.detectors import ner as ner_mod

logger = logging.getLogger(__name__)


def _patch_abai_to_cuda():
    """Force ab-ai pipeline to load on GPU (device=0)."""
    orig = abai_mod.AbAIPIIDetector._load_model

    def _load_model_cuda(self):
        from transformers import pipeline
        from huggingface_hub import login

        hf_token = os.getenv("HF_TOKEN")
        if hf_token:
            try:
                login(token=hf_token)
            except Exception as e:
                logger.warning(f"HF auth failed: {e}")

        device = 0 if torch.cuda.is_available() else -1
        self._model = pipeline(
            "token-classification",
            model="ab-ai/pii_model",
            aggregation_strategy="simple",
            device=device,
        )
        print(f"[gpu-patch] ab-ai pipeline device={device}")

    abai_mod.AbAIPIIDetector._load_model = _load_model_cuda
    return orig


def _patch_spacy_to_cuda():
    """Force spaCy model to use GPU via spacy.require_gpu()."""
    orig = ner_mod.NERPIIDetector._load_spacy

    def _load_spacy_cuda(self):
        import spacy

        try:
            spacy.require_gpu()
            print("[gpu-patch] spaCy require_gpu() OK")
        except Exception as e:
            print(f"[gpu-patch] spaCy require_gpu() failed: {e} — falling back to prefer_gpu()")
            try:
                spacy.prefer_gpu()
            except Exception as e2:
                print(f"[gpu-patch] spaCy prefer_gpu() also failed: {e2}")

        model_name = self._ner_config.model or "en_core_web_trf"
        self._model = spacy.load(model_name)

    ner_mod.NERPIIDetector._load_spacy = _load_spacy_cuda
    return orig


def main():
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    _patch_abai_to_cuda()
    _patch_spacy_to_cuda()

    # Import AFTER patching so the evaluator's detector instantiations hit our
    # patched loaders.
    import run_phase2_evaluation as ev

    # Monkey-patch the output path so we don't overwrite the CPU run.
    orig_main = ev.main

    def main_with_gpu_output():
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(ev.__file__)))
        gpu_out = os.path.join(base_dir, "docs", "phase2_results_gpu.json")

        # Run main() but after it writes phase2_results.json we'll rename.
        cpu_out = os.path.join(base_dir, "docs", "phase2_results.json")
        cpu_backup = None
        if os.path.exists(cpu_out):
            cpu_backup = cpu_out + ".cpu.bak"
            os.replace(cpu_out, cpu_backup)
            print(f"[gpu] backed up existing CPU results to {cpu_backup}")

        try:
            result = orig_main()
        finally:
            if os.path.exists(cpu_out):
                os.replace(cpu_out, gpu_out)
                print(f"[gpu] wrote {gpu_out}")
            if cpu_backup and os.path.exists(cpu_backup):
                os.replace(cpu_backup, cpu_out)
                print(f"[gpu] restored CPU results at {cpu_out}")
        return result

    return main_with_gpu_output()


if __name__ == "__main__":
    main()
