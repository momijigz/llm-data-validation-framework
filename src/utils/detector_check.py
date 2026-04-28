"""Detector availability check and installation helper."""

import subprocess
import sys
import logging
from typing import Dict, List, Tuple

logger = logging.getLogger(__name__)


def check_spacy() -> Tuple[bool, str]:
    """Check if spaCy and en_core_web_trf model are available."""
    try:
        import spacy
        try:
            spacy.load("en_core_web_trf")
            return True, f"spaCy {spacy.__version__} with en_core_web_trf"
        except OSError:
            return False, "spaCy installed but en_core_web_trf model missing"
    except ImportError:
        return False, "spaCy not installed"


def check_transformers() -> Tuple[bool, str]:
    """Check if transformers and torch are available for ab-ai detector."""
    try:
        import transformers
        import torch
        return True, f"transformers {transformers.__version__}, torch {torch.__version__}"
    except ImportError as e:
        missing = str(e).split("'")[1] if "'" in str(e) else "transformers/torch"
        return False, f"{missing} not installed"


def check_all_detectors() -> Dict[str, Tuple[bool, str]]:
    """Check availability of all PII detectors.

    Returns:
        Dict mapping detector name to (available, status_message)
    """
    return {
        "regex": (True, "Always available (built-in)"),
        "spacy": check_spacy(),
        "ab_ai": check_transformers(),
    }


def install_spacy(include_model: bool = True) -> bool:
    """Install spaCy and download en_core_web_trf model.

    Args:
        include_model: Also download the en_core_web_trf model

    Returns:
        True if installation succeeded
    """
    try:
        logger.info("Installing spaCy...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "spacy", "-q"])

        if include_model:
            logger.info("Downloading en_core_web_trf model...")
            subprocess.check_call([sys.executable, "-m", "spacy", "download", "en_core_web_trf", "-q"])

        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install spaCy: {e}")
        return False


def install_transformers() -> bool:
    """Install transformers and torch for ab-ai detector.

    Returns:
        True if installation succeeded
    """
    try:
        logger.info("Installing transformers and torch...")
        subprocess.check_call([
            sys.executable, "-m", "pip", "install",
            "transformers", "torch", "huggingface-hub", "-q"
        ])
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"Failed to install transformers: {e}")
        return False


def install_missing_detectors(auto_install: bool = False) -> Dict[str, bool]:
    """Check and optionally install missing detectors.

    Args:
        auto_install: If True, automatically install missing packages

    Returns:
        Dict mapping detector name to installation success
    """
    status = check_all_detectors()
    results = {}

    for name, (available, message) in status.items():
        if available:
            results[name] = True
            continue

        if not auto_install:
            results[name] = False
            continue

        # Auto-install
        if name == "spacy":
            results[name] = install_spacy()
        elif name == "ab_ai":
            results[name] = install_transformers()
        else:
            results[name] = False

    return results


def print_detector_status():
    """Print detector availability status to console."""
    status = check_all_detectors()

    print("\n" + "=" * 60)
    print("PII Detector Availability")
    print("=" * 60)

    all_available = True
    for name, (available, message) in status.items():
        icon = "✓" if available else "✗"
        print(f"  {icon} {name:12} {message}")
        if not available:
            all_available = False

    if not all_available:
        print("\n" + "-" * 60)
        print("To install missing detectors:")
        print()

        spacy_available, _ = status["spacy"]
        abai_available, _ = status["ab_ai"]

        if not spacy_available:
            print("  # spaCy (for NER detection):")
            print("  pip install spacy")
            print("  python -m spacy download en_core_web_trf")
            print()

        if not abai_available:
            print("  # Ab-AI (for high-accuracy ML detection):")
            print("  pip install transformers torch huggingface-hub")
            print()

    print("=" * 60 + "\n")

    return all_available


def ensure_detectors_available(required: List[str] = None, auto_install: bool = False) -> bool:
    """Ensure required detectors are available, optionally installing them.

    Args:
        required: List of required detector names. If None, all are optional.
        auto_install: Automatically install missing detectors

    Returns:
        True if all required detectors are available
    """
    status = check_all_detectors()

    if required is None:
        # All detectors optional - just log status
        for name, (available, message) in status.items():
            if available:
                logger.info(f"Detector '{name}' available: {message}")
            else:
                logger.warning(f"Detector '{name}' not available: {message}")
        return True

    # Check required detectors
    missing = []
    for name in required:
        available, message = status.get(name, (False, "Unknown detector"))
        if not available:
            missing.append(name)

    if not missing:
        return True

    if auto_install:
        logger.info(f"Installing missing detectors: {missing}")
        results = install_missing_detectors(auto_install=True)

        # Re-check
        still_missing = [name for name in missing if not results.get(name, False)]
        if still_missing:
            logger.error(f"Failed to install detectors: {still_missing}")
            return False
        return True

    logger.error(f"Missing required detectors: {missing}")
    print_detector_status()
    return False
