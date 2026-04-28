"""Fuzzy deduplication using MinHash with Jaccard similarity."""

import hashlib
import random
import re
from typing import Dict, Any, List, Tuple, Optional, Set
from dataclasses import dataclass

from validation.deduplication.config import (
    MinHashConfig,
    TokenizationMethod,
    NormalizationMethod,
)
from validation.deduplication.models import (
    DuplicateRecord,
    DeduplicationResult,
    DeduplicationBatchResult,
)

_MAX_HASH = (1 << 32) - 1
_MERSENNE_PRIME = (1 << 61) - 1


@dataclass
class MinHashSignature:
    """MinHash signature for a document."""
    record_id: str
    signature: Tuple[int, ...]
    token_count: int = 0


@dataclass
class SimilarPair:
    """A pair of similar documents."""
    id1: str
    id2: str
    similarity: float


class MinHashDeduplicator:
    """Fuzzy duplicate detection using MinHash with LSH."""

    def __init__(self, config: MinHashConfig = None):
        self.config = config or MinHashConfig()
        self._num_bands, self._rows_per_band = self.config.get_lsh_params()

        # Generate hash functions with fixed seed for reproducibility
        rng = random.Random(42)
        self._hash_funcs = [
            (rng.randint(1, _MERSENNE_PRIME - 1), rng.randint(0, _MERSENNE_PRIME - 1))
            for _ in range(self.config.num_perm)
        ]

        self._signatures: Dict[str, MinHashSignature] = {}
        self._lsh_index: Dict[int, Dict[int, List[str]]] = {i: {} for i in range(self._num_bands)}
        self._similar_pairs: List[SimilarPair] = []
        self._stats = self._default_stats()

    def _default_stats(self) -> Dict[str, Any]:
        return {'texts_processed': 0, 'unique_count': 0, 'duplicate_count': 0}

    def normalize(self, text: str) -> str:
        """Normalize text before tokenization."""
        if not text:
            return ""

        method = self.config.normalization
        if method == NormalizationMethod.NONE:
            return text

        result = text
        if method in (NormalizationMethod.LOWERCASE, NormalizationMethod.FULL):
            if not self.config.case_sensitive:
                result = result.lower()

        if method in (NormalizationMethod.WHITESPACE, NormalizationMethod.FULL):
            if self.config.ignore_whitespace:
                result = re.sub(r'\s+', ' ', result).strip()

        return result

    def tokenize(self, text: str) -> Set[str]:
        """Tokenize text into a set of tokens."""
        if not text:
            return set()

        method = self.config.tokenization
        n = self.config.ngram_size

        if method == TokenizationMethod.NGRAMS:
            return {text} if len(text) < n else {text[i:i + n] for i in range(len(text) - n + 1)}

        if method == TokenizationMethod.SHINGLES:
            words = text.split()
            if len(words) < n:
                return {' '.join(words)}
            return {' '.join(words[i:i + n]) for i in range(len(words) - n + 1)}

        return set(text.split())  # Default: WORDS

    def _hash_token(self, token: str) -> int:
        """Hash a token to a 32-bit integer."""
        h = hashlib.md5(token.encode('utf-8')).digest()
        return int.from_bytes(h[:4], byteorder='big')

    def compute_signature(self, text: str) -> Tuple[int, ...]:
        """Compute MinHash signature for text."""
        tokens = self.tokenize(self.normalize(text))
        if not tokens:
            return tuple([_MAX_HASH] * self.config.num_perm)

        token_hashes = [self._hash_token(t) for t in tokens]
        return tuple(
            min(((a * h + b) % _MERSENNE_PRIME) % _MAX_HASH for h in token_hashes)
            for a, b in self._hash_funcs
        )

    def estimate_similarity(self, sig1: Tuple[int, ...], sig2: Tuple[int, ...]) -> float:
        """Estimate Jaccard similarity from MinHash signatures."""
        if len(sig1) != len(sig2):
            raise ValueError("Signatures must have the same length")
        if not sig1:
            return 0.0
        return sum(a == b for a, b in zip(sig1, sig2)) / len(sig1)

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute estimated Jaccard similarity between two texts."""
        return self.estimate_similarity(self.compute_signature(text1), self.compute_signature(text2))

    def compute_exact_jaccard(self, text1: str, text2: str) -> float:
        """Compute exact Jaccard similarity (for verification)."""
        tokens1 = self.tokenize(self.normalize(text1))
        tokens2 = self.tokenize(self.normalize(text2))

        if not tokens1 and not tokens2:
            return 1.0
        if not tokens1 or not tokens2:
            return 0.0

        return len(tokens1 & tokens2) / len(tokens1 | tokens2)

    def _get_band_hash(self, signature: Tuple[int, ...], band_idx: int) -> int:
        """Get hash for a specific band of the signature."""
        start = band_idx * self._rows_per_band
        return hash(signature[start:start + self._rows_per_band])

    def add_to_index(self, record_id: str, text: str, signature: Tuple[int, ...] = None) -> MinHashSignature:
        """Add a document to the LSH index."""
        normalized = self.normalize(text)
        tokens = self.tokenize(normalized)
        if signature is None:
            signature = self.compute_signature(text)

        minhash_sig = MinHashSignature(record_id=record_id, signature=signature, token_count=len(tokens))
        self._signatures[record_id] = minhash_sig

        for band_idx in range(self._num_bands):
            band_hash = self._get_band_hash(signature, band_idx)
            self._lsh_index[band_idx].setdefault(band_hash, []).append(record_id)

        return minhash_sig

    def find_candidates(self, signature: Tuple[int, ...]) -> Set[str]:
        """Find candidate similar documents using LSH."""
        candidates = set()
        for band_idx in range(self._num_bands):
            band_hash = self._get_band_hash(signature, band_idx)
            if band_hash in self._lsh_index[band_idx]:
                candidates.update(self._lsh_index[band_idx][band_hash])
        return candidates

    def find_similar(self, text: str, exclude_id: Optional[str] = None) -> List[Tuple[str, float]]:
        """Find documents similar to the query text, sorted by similarity."""
        signature = self.compute_signature(text)
        candidates = self.find_candidates(signature)
        if exclude_id:
            candidates.discard(exclude_id)

        results = [
            (cid, self.estimate_similarity(signature, self._signatures[cid].signature))
            for cid in candidates
        ]
        results = [(cid, sim) for cid, sim in results if sim >= self.config.threshold]
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def process_batch(
        self,
        records: List[Tuple[str, str]],
        reset_index: bool = True
    ) -> DeduplicationBatchResult:
        """Process batch of records for fuzzy deduplication."""
        if reset_index:
            self.reset_index()

        duplicates: List[DuplicateRecord] = []
        kept_ids, removed_ids = [], []
        hash_to_ids: Dict[str, List[str]] = {}

        for record_id, text in records:
            self._stats['texts_processed'] += 1
            if not text:
                continue

            signature = self.compute_signature(text)
            sig_hash = str(hash(signature))
            hash_to_ids.setdefault(sig_hash, []).append(record_id)

            # Find best match before adding to index
            original_id, best_similarity = None, 0.0
            for candidate_id in self.find_candidates(signature):
                similarity = self.estimate_similarity(signature, self._signatures[candidate_id].signature)
                if similarity >= self.config.threshold:
                    if self.config.track_similar_pairs:
                        self._similar_pairs.append(SimilarPair(candidate_id, record_id, similarity))
                    if similarity > best_similarity:
                        best_similarity, original_id = similarity, candidate_id

            self.add_to_index(record_id, text, signature)
            is_duplicate = original_id is not None

            if is_duplicate:
                self._stats['duplicate_count'] += 1
                removed_ids.append(record_id)
            else:
                self._stats['unique_count'] += 1
                kept_ids.append(record_id)

            duplicates.append(DuplicateRecord(
                record_id=record_id,
                content_hash=sig_hash if self.config.include_similarity_scores else "",
                is_duplicate=is_duplicate,
                original_id=original_id,
                occurrence_count=0,  # Will be updated in second pass below
                text_preview=text[:100] if self.config.audit.include_context else None,
                similarity_score=best_similarity if is_duplicate else None,
            ))

        # Second pass: compute occurrence_count as the size of each duplicate group
        # Build group mapping: each original maps to all its duplicates + itself
        group_counts: Dict[str, int] = {}
        for record in duplicates:
            # Find the root of the group (the original)
            root = record.original_id if record.original_id else record.record_id
            group_counts[root] = group_counts.get(root, 0) + 1
        for record in duplicates:
            root = record.original_id if record.original_id else record.record_id
            record.occurrence_count = group_counts[root]

        return DeduplicationBatchResult(
            result=DeduplicationResult(
                total_records=len(records),
                unique_records=len(kept_ids),
                duplicate_records=len(removed_ids),
                duplicates=duplicates,
                stats=self.get_stats(),
            ),
            kept_ids=kept_ids,
            removed_ids=removed_ids,
            hash_to_ids=hash_to_ids,
        )

    def process(self, text: str) -> DeduplicationResult:
        """Process single text for fuzzy deduplication."""
        self._stats['texts_processed'] += 1

        if not text:
            return DeduplicationResult(
                total_records=1, unique_records=1, duplicate_records=0,
                duplicates=[], stats=self.get_stats(),
            )

        signature = self.compute_signature(text)
        similar = self.find_similar(text)
        is_duplicate = bool(similar)

        self._stats['duplicate_count' if is_duplicate else 'unique_count'] += 1

        return DeduplicationResult(
            total_records=1,
            unique_records=0 if is_duplicate else 1,
            duplicate_records=1 if is_duplicate else 0,
            duplicates=[DuplicateRecord(
                record_id=f"record_{self._stats['texts_processed']}",
                content_hash=str(hash(signature)),
                is_duplicate=is_duplicate,
                original_id=similar[0][0] if similar else None,
                occurrence_count=1,
                text_preview=text[:100] if self.config.audit.include_context else None,
            )],
            stats=self.get_stats(),
        )

    def is_duplicate(self, text: str) -> bool:
        """Quick check if text is similar to any indexed document."""
        return bool(text and self.find_similar(text))

    def reset_index(self) -> None:
        """Clear the LSH index and signatures."""
        self._signatures.clear()
        self._similar_pairs.clear()
        for band in self._lsh_index.values():
            band.clear()
        self._stats = self._default_stats()

    def get_index_size(self) -> int:
        """Get number of documents in index."""
        return len(self._signatures)

    def get_similar_pairs(self) -> List[SimilarPair]:
        """Get all similar pairs found during processing."""
        return self._similar_pairs.copy()

    def deduplicate_texts(self, texts: list) -> Dict[str, Any]:
        """Simple interface for fuzzy deduplication of text list."""
        result = self.process_batch([(str(i), t) for i, t in enumerate(texts)])
        return {
            'unique_texts': [texts[int(rid)] for rid in result.kept_ids],
            'total': len(texts),
            'unique': len(result.kept_ids),
            'duplicates': len(result.removed_ids),
            'duplicate_rate': result.result.duplicate_rate,
            'similar_pairs': [
                {'id1': int(p.id1), 'id2': int(p.id2), 'similarity': round(p.similarity, 3)}
                for p in self._similar_pairs
            ],
        }

    def find_duplicates(self, texts: list) -> List[Dict[str, Any]]:
        """Find all near-duplicate groups in a list of texts."""
        self.process_batch([(str(i), t) for i, t in enumerate(texts)])
        return [
            {
                'indices': (int(p.id1), int(p.id2)),
                'similarity': round(p.similarity, 3),
                'text1_preview': texts[int(p.id1)][:50],
                'text2_preview': texts[int(p.id2)][:50],
            }
            for p in self._similar_pairs
        ]

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        return {
            **self._stats,
            'index_size': len(self._signatures),
            'similar_pairs_found': len(self._similar_pairs),
            'num_perm': self.config.num_perm,
            'threshold': self.config.threshold,
            'num_bands': self._num_bands,
            'rows_per_band': self._rows_per_band,
            'tokenization': self.config.tokenization.value,
        }
