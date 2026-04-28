#!/usr/bin/env python3
"""CLI entry point for running detector evaluations."""

import argparse
import logging
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from evaluation.evaluator import EvaluationRunner
from evaluation.report import ReportGenerator
from evaluation.latex_generator import LaTeXGenerator


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate LLM Data Governance Framework detectors"
    )
    parser.add_argument(
        "--category",
        choices=["pii", "toxicity", "deduplication", "all"],
        default="all",
        help="Which detector category to evaluate (default: all)",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default=None,
        help="Specific detector name (e.g., 'regex', 'lexical', 'exact')",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="testing_data",
        help="Directory containing test data JSONL files (default: testing_data)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path for JSON report output",
    )
    parser.add_argument(
        "--latex",
        action="store_true",
        help="Generate LaTeX tables and confusion matrix diagrams",
    )
    parser.add_argument(
        "--latex-dir",
        type=str,
        default=None,
        help="Directory for LaTeX output (default: src/evaluation/latex_output)",
    )
    parser.add_argument(
        "--pipeline",
        action="store_true",
        help="Run full cascade pipeline evaluation on mixed dataset (dedup → PII → toxicity)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress console output",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )

    args = parser.parse_args()

    # Configure logging
    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    runner = EvaluationRunner(data_dir=args.data_dir)
    detector_names = [args.detector] if args.detector else None

    # Run evaluations
    individual_results = None
    if args.pipeline:
        # Pipeline mode: run individual detectors first, then cascade pipeline
        individual_results = {}
        individual_results["pii"] = runner.evaluate_pii(detector_names)
        individual_results["toxicity"] = runner.evaluate_toxicity(detector_names)
        individual_results["deduplication"] = runner.evaluate_deduplication(detector_names)
        # Then run pipeline cascade on mixed dataset
        results = runner.evaluate_pipeline()
    else:
        results = {}
        if args.category in ("pii", "all"):
            results["pii"] = runner.evaluate_pii(detector_names)
        if args.category in ("toxicity", "all"):
            results["toxicity"] = runner.evaluate_toxicity(detector_names)
        if args.category in ("deduplication", "all"):
            results["deduplication"] = runner.evaluate_deduplication(detector_names)

    reporter = ReportGenerator()

    # Console output
    if not args.quiet:
        if individual_results:
            print(reporter.generate_console(individual_results, pipeline_mode=False))
        print(reporter.generate_console(results, pipeline_mode=args.pipeline))

    # JSON output
    if args.output:
        reporter.generate_json(results, args.output)
        print(f"\nJSON report written to: {args.output}")

    # LaTeX output
    # if args.latex:
    #     latex_dir = args.latex_dir or str(
    #         Path(__file__).parent.parent / "src" / "evaluation" / "latex_output"
    #     )
    #     latex_gen = LaTeXGenerator(output_dir=latex_dir)
    #     latex_gen.generate_all(results, individual_results=individual_results)
    #     print(f"\nLaTeX files written to: {latex_dir}")


if __name__ == "__main__":
    main()
