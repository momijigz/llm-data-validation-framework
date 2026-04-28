#!/usr/bin/env python3
"""CLI tool to check and install PII detectors."""

import argparse
import sys
from pathlib import Path

# Add src to path
src_path = Path(__file__).parent.parent / "src"
sys.path.insert(0, str(src_path))

from utils.detector_check import (
    print_detector_status,
    check_all_detectors,
    install_spacy,
    install_transformers,
)


def main():
    parser = argparse.ArgumentParser(
        description="Check and install PII detectors for the data governance framework"
    )
    parser.add_argument(
        "--install",
        choices=["all", "spacy", "ab_ai"],
        help="Install missing detector(s)"
    )
    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Only show errors"
    )

    args = parser.parse_args()

    if args.install:
        status = check_all_detectors()

        if args.install in ("all", "spacy"):
            if not status["spacy"][0]:
                print("Installing spaCy...")
                if install_spacy():
                    print("✓ spaCy installed successfully")
                else:
                    print("✗ Failed to install spaCy")
                    sys.exit(1)
            elif not args.quiet:
                print("✓ spaCy already installed")

        if args.install in ("all", "ab_ai"):
            if not status["ab_ai"][0]:
                print("Installing transformers/torch...")
                if install_transformers():
                    print("✓ transformers installed successfully")
                else:
                    print("✗ Failed to install transformers")
                    sys.exit(1)
            elif not args.quiet:
                print("✓ transformers already installed")

        print("\nUpdated status:")

    # Show status
    all_available = print_detector_status()

    sys.exit(0 if all_available else 1)


if __name__ == "__main__":
    main()
