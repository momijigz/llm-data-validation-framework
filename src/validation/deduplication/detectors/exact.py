"""Exact deduplication using SHA-256 hash-based matching."""

import hashlib
import json
import logging
from pathlib import Path
from typing import Dict, Any, Optional

from validation.deduplication.config import DeduplicationConfig, HashAlgorithm
from .base import BaseDeduplicator

logger = logging.getLogger(__name__)


class ExactDeduplicator(BaseDeduplicator):
    """
    Exact duplicate detection using cryptographic hashing.

    Uses SHA-256 (default) or other hash algorithms to detect
    exact duplicates. Text is normalized before hashing based
    on configuration.

    Features:
        - SHA-256 or xxHash algorithms
        - Configurable text normalization
        - Persistent hash index (optional)
        - Memory-efficient streaming support

    Performance:
        - SHA-256: ~500MB/s on modern CPUs
        - xxHash: ~10GB/s (non-cryptographic, faster)
        - Memory: O(n) where n = unique records

    Usage:
        # Default (SHA-256 with full normalization)
        dedup = ExactDeduplicator()

        # Check single text
        result = dedup.process("Some text content")
        print(f"Is duplicate: {result.duplicates[0].is_duplicate}")

        # Batch processing
        records = [
            ("id1", "First document"),
            ("id2", "Second document"),
            ("id3", "First document"),  # Duplicate of id1
        ]
        batch_result = dedup.process_batch(records)
        print(f"Duplicates: {batch_result.removed_ids}")  # ['id3']

        # Fast mode with xxHash
        fast_config = DeduplicationConfig.fast_preset()
        fast_dedup = ExactDeduplicator(fast_config)
    """

    def __init__(self, config: DeduplicationConfig = None):
        """
        Initialize exact deduplicator.

        Args:
            config: Deduplication configuration
        """
        super().__init__(config)
        self._xxhash_available = self._check_xxhash()

        # Load persisted index if configured
        if self.config.store_hashes and self.config.hash_index_path:
            self._load_index()

    def _check_xxhash(self) -> bool:
        """Check if xxhash is available."""
        try:
            import xxhash
            return True
        except ImportError:
            if self.config.hash_algorithm == HashAlgorithm.XXHASH:
                logger.warning(
                    "xxhash not installed, falling back to SHA-256. "
                    "Install with: pip install xxhash"
                )
            return False

    # =========================================================================
    # HASH COMPUTATION
    # =========================================================================

    def compute_hash(self, text: str) -> str:
        """
        Compute hash for normalized text.

        Args:
            text: Normalized text to hash

        Returns:
            Hexadecimal hash string
        """
        if not text:
            return ""

        encoded = text.encode('utf-8')
        algorithm = self.config.hash_algorithm

        if algorithm == HashAlgorithm.SHA256:
            return hashlib.sha256(encoded).hexdigest()

        elif algorithm == HashAlgorithm.XXHASH:
            if self._xxhash_available:
                import xxhash
                return xxhash.xxh64(encoded).hexdigest()
            else:
                # Fallback to SHA-256
                return hashlib.sha256(encoded).hexdigest()

        else:
            # Default fallback
            return hashlib.sha256(encoded).hexdigest()

    # =========================================================================
    # PERSISTENCE
    # =========================================================================

    def _load_index(self) -> None:
        """Load hash index from disk."""
        if not self.config.hash_index_path:
            return

        path = Path(self.config.hash_index_path)
        if not path.exists():
            logger.debug(f"No existing index at {path}")
            return

        try:
            with open(path, 'r') as f:
                data = json.load(f)
                self._hash_index = data.get('index', {})
                self._hash_counts = data.get('counts', {})
                logger.info(f"Loaded {len(self._hash_index)} hashes from {path}")
        except Exception as e:
            logger.error(f"Failed to load index from {path}: {e}")

    def save_index(self) -> None:
        """Save hash index to disk."""
        if not self.config.store_hashes or not self.config.hash_index_path:
            return

        path = Path(self.config.hash_index_path)
        path.parent.mkdir(parents=True, exist_ok=True)

        try:
            data = {
                'index': self._hash_index,
                'counts': self._hash_counts,
                'algorithm': self.config.hash_algorithm.value,
                'normalization': self.config.normalization.value,
            }
            with open(path, 'w') as f:
                json.dump(data, f)
            logger.info(f"Saved {len(self._hash_index)} hashes to {path}")
        except Exception as e:
            logger.error(f"Failed to save index to {path}: {e}")

    # =========================================================================
    # CONVENIENCE METHODS
    # =========================================================================

    def deduplicate_texts(self, texts: list) -> Dict[str, Any]:
        """
        Simple interface for deduplicating a list of texts.

        Args:
            texts: List of text strings

        Returns:
            Dict with unique texts and statistics
        """
        records = [(str(i), text) for i, text in enumerate(texts)]
        result = self.process_batch(records)

        unique_texts = [
            texts[int(record_id)]
            for record_id in result.kept_ids
        ]

        return {
            'unique_texts': unique_texts,
            'total': len(texts),
            'unique': len(unique_texts),
            'duplicates': len(result.removed_ids),
            'duplicate_rate': result.result.duplicate_rate,
        }

    def find_duplicates(self, texts: list) -> Dict[str, list]:
        """
        Find all duplicate groups in a list of texts.

        Args:
            texts: List of text strings

        Returns:
            Dict mapping hash to list of indices with that content
        """
        records = [(str(i), text) for i, text in enumerate(texts)]
        result = self.process_batch(records)

        # Only return groups with duplicates
        return {
            hash_val: [int(idx) for idx in indices]
            for hash_val, indices in result.hash_to_ids.items()
            if len(indices) > 1
        }

    # =========================================================================
    # STATISTICS
    # =========================================================================

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics with algorithm info."""
        stats = super().get_stats()
        stats['algorithm'] = self.config.hash_algorithm.value
        stats['normalization'] = self.config.normalization.value
        return stats
