"""Configuration for deduplication detectors."""

from dataclasses import dataclass, field
from typing import List, Optional, Set
from enum import Enum

from validation.base import BaseValidatorConfig, BaseAuditConfig, BasePerformanceConfig


class HashAlgorithm(Enum):
    """Supported hash algorithms for exact deduplication."""
    SHA256 = "sha256"
    XXHASH = "xxhash"  # Fast non-cryptographic hash


class TokenizationMethod(Enum):
    """Tokenization methods for MinHash."""
    WORDS = "words"  # Split on whitespace
    NGRAMS = "ngrams"  # Character n-grams
    SHINGLES = "shingles"  # Word n-grams (shingles)


class NormalizationMethod(Enum):
    """Text normalization methods before hashing."""
    NONE = "none"
    LOWERCASE = "lowercase"
    WHITESPACE = "whitespace"  # Normalize whitespace
    FULL = "full"  # Lowercase + whitespace + strip


@dataclass
class DeduplicationConfig(BaseValidatorConfig):
    """
    Configuration for deduplication detection.

    Attributes:
        hash_algorithm: Hash algorithm for exact deduplication
        normalization: Text normalization before hashing
        store_hashes: Whether to persist hash index
        hash_index_path: Path to store hash index (if store_hashes=True)
        track_first_occurrence: Track which record was the original
        include_hash_in_result: Include computed hash in results
        case_sensitive: Whether comparison is case-sensitive
        ignore_whitespace: Normalize whitespace before comparison

    Usage:
        # Default config
        config = DeduplicationConfig()

        # Fast config with xxhash
        config = DeduplicationConfig(
            hash_algorithm=HashAlgorithm.XXHASH,
            normalization=NormalizationMethod.FULL,
        )

        # Strict config (case-sensitive, no normalization)
        config = DeduplicationConfig(
            normalization=NormalizationMethod.NONE,
            case_sensitive=True,
        )
    """
    name: str = "deduplication"

    # Hash settings
    hash_algorithm: HashAlgorithm = HashAlgorithm.SHA256

    # Normalization
    normalization: NormalizationMethod = NormalizationMethod.FULL
    case_sensitive: bool = False
    ignore_whitespace: bool = True

    # Storage
    store_hashes: bool = False
    hash_index_path: Optional[str] = None

    # Result options
    track_first_occurrence: bool = True
    include_hash_in_result: bool = False

    # Performance
    performance: BasePerformanceConfig = field(
        default_factory=lambda: BasePerformanceConfig(batch_size=1000)
    )

    # Audit
    audit: BaseAuditConfig = field(
        default_factory=lambda: BaseAuditConfig(include_original_text=False)
    )

    def validate(self) -> List[str]:
        """Validate configuration values."""
        errors = super().validate()

        if self.store_hashes and not self.hash_index_path:
            errors.append("hash_index_path required when store_hashes=True")

        return errors

    # =========================================================================
    # PRESETS
    # =========================================================================

    @classmethod
    def fast_preset(cls) -> 'DeduplicationConfig':
        """Fast deduplication with xxhash (non-cryptographic)."""
        return cls(
            name="fast",
            hash_algorithm=HashAlgorithm.XXHASH,
            normalization=NormalizationMethod.FULL,
            performance=BasePerformanceConfig(batch_size=5000),
        )

    @classmethod
    def strict_preset(cls) -> 'DeduplicationConfig':
        """Strict deduplication (case-sensitive, no normalization)."""
        return cls(
            name="strict",
            hash_algorithm=HashAlgorithm.SHA256,
            normalization=NormalizationMethod.NONE,
            case_sensitive=True,
            ignore_whitespace=False,
        )

    @classmethod
    def normalized_preset(cls) -> 'DeduplicationConfig':
        """Normalized deduplication (catches more duplicates)."""
        return cls(
            name="normalized",
            hash_algorithm=HashAlgorithm.SHA256,
            normalization=NormalizationMethod.FULL,
            case_sensitive=False,
            ignore_whitespace=True,
        )


@dataclass
class MinHashConfig(BaseValidatorConfig):
    """
    Configuration for MinHash-based fuzzy deduplication.

    MinHash uses Locality Sensitive Hashing (LSH) to efficiently find
    near-duplicates based on Jaccard similarity of token sets.

    Attributes:
        num_perm: Number of permutations for MinHash signature (higher = more accurate)
        threshold: Jaccard similarity threshold for duplicate detection (0.0-1.0)
        tokenization: Method for tokenizing text into sets
        ngram_size: Size of n-grams when using NGRAMS or SHINGLES tokenization
        num_bands: Number of bands for LSH (auto-calculated if None)
        rows_per_band: Rows per band for LSH (auto-calculated if None)
        normalization: Text normalization before tokenization
        case_sensitive: Whether comparison is case-sensitive
        ignore_whitespace: Normalize whitespace before comparison

    Usage:
        # Default config (0.8 threshold, word tokenization)
        config = MinHashConfig()

        # High precision config
        config = MinHashConfig(
            num_perm=256,
            threshold=0.9,
            tokenization=TokenizationMethod.SHINGLES,
            ngram_size=3,
        )

        # Fast config for large datasets
        config = MinHashConfig.fast_preset()
    """
    name: str = "minhash"

    # MinHash parameters
    num_perm: int = 128  # Number of permutations (signature size)
    threshold: float = 0.8  # Jaccard similarity threshold

    # Tokenization
    tokenization: TokenizationMethod = TokenizationMethod.NGRAMS
    ngram_size: int = 3  # For NGRAMS or SHINGLES tokenization

    # LSH parameters (auto-calculated if None)
    num_bands: Optional[int] = None
    rows_per_band: Optional[int] = None

    # Normalization
    normalization: NormalizationMethod = NormalizationMethod.FULL
    case_sensitive: bool = False
    ignore_whitespace: bool = True

    # Result options
    include_similarity_scores: bool = True
    track_similar_pairs: bool = True

    # Performance
    performance: BasePerformanceConfig = field(
        default_factory=lambda: BasePerformanceConfig(batch_size=1000)
    )

    # Audit
    audit: BaseAuditConfig = field(
        default_factory=lambda: BaseAuditConfig(include_original_text=False)
    )

    def validate(self) -> List[str]:
        """Validate configuration values."""
        errors = super().validate()

        if self.num_perm < 16:
            errors.append("num_perm must be at least 16 for reasonable accuracy")

        if not 0.0 < self.threshold <= 1.0:
            errors.append("threshold must be between 0.0 (exclusive) and 1.0 (inclusive)")

        if self.ngram_size < 1:
            errors.append("ngram_size must be at least 1")

        if self.num_bands is not None and self.rows_per_band is not None:
            if self.num_bands * self.rows_per_band != self.num_perm:
                errors.append(
                    f"num_bands * rows_per_band ({self.num_bands * self.rows_per_band}) "
                    f"must equal num_perm ({self.num_perm})"
                )

        return errors

    def get_lsh_params(self) -> tuple:
        """
        Get LSH parameters (num_bands, rows_per_band).

        If not explicitly set, calculates optimal values based on
        threshold and num_perm.

        Returns:
            Tuple of (num_bands, rows_per_band)
        """
        if self.num_bands is not None and self.rows_per_band is not None:
            return self.num_bands, self.rows_per_band

        # Calculate optimal LSH parameters for the given threshold
        # The probability of being a candidate pair is approximately:
        # P = 1 - (1 - s^r)^b where s=similarity, r=rows_per_band, b=num_bands
        # We want P ≈ 0.5 at s = threshold

        import math

        best_b, best_r = 1, self.num_perm
        best_error = float('inf')

        for b in range(1, self.num_perm + 1):
            if self.num_perm % b != 0:
                continue
            r = self.num_perm // b

            # Calculate the threshold at which P = 0.5
            # t ≈ (1/b)^(1/r)
            estimated_threshold = (1.0 / b) ** (1.0 / r)
            error = abs(estimated_threshold - self.threshold)

            if error < best_error:
                best_error = error
                best_b, best_r = b, r

        return best_b, best_r

    # =========================================================================
    # PRESETS
    # =========================================================================

    @classmethod
    def fast_preset(cls) -> 'MinHashConfig':
        """Fast fuzzy deduplication for large datasets."""
        return cls(
            name="fast",
            num_perm=64,
            threshold=0.8,
            tokenization=TokenizationMethod.NGRAMS,
            ngram_size=3,
            performance=BasePerformanceConfig(batch_size=5000),
        )

    @classmethod
    def accurate_preset(cls) -> 'MinHashConfig':
        """High accuracy fuzzy deduplication."""
        return cls(
            name="accurate",
            num_perm=256,
            threshold=0.85,
            tokenization=TokenizationMethod.SHINGLES,
            ngram_size=3,
        )

    @classmethod
    def strict_preset(cls) -> 'MinHashConfig':
        """Strict fuzzy deduplication (high threshold)."""
        return cls(
            name="strict",
            num_perm=128,
            threshold=0.95,
            tokenization=TokenizationMethod.SHINGLES,
            ngram_size=5,
        )


class SimilarityMetric(Enum):
    """Similarity metrics for semantic matching."""
    COSINE = "cosine"  # Cosine similarity (default)
    EUCLIDEAN = "euclidean"  # Euclidean distance (converted to similarity)
    DOT_PRODUCT = "dot_product"  # Dot product similarity


@dataclass
class SemanticConfig(BaseValidatorConfig):
    """
    Configuration for semantic deduplication using sentence embeddings.

    Uses Sentence-BERT models to generate dense embeddings and find
    semantically similar documents based on cosine similarity.

    Attributes:
        model_name: Sentence-BERT model name (default: all-MiniLM-L6-v2)
        threshold: Cosine similarity threshold for duplicate detection (0.0-1.0)
        similarity_metric: Metric for comparing embeddings
        batch_size: Batch size for embedding computation
        use_gpu: Whether to use GPU for embedding computation
        normalize_embeddings: Whether to L2-normalize embeddings
        max_seq_length: Maximum sequence length for the model
        show_progress: Show progress bar during embedding

    Usage:
        # Default config (all-MiniLM-L6-v2, 0.85 threshold)
        config = SemanticConfig()

        # High accuracy with larger model
        config = SemanticConfig(
            model_name="all-mpnet-base-v2",
            threshold=0.9,
        )

        # Fast config for large datasets
        config = SemanticConfig.fast_preset()
    """
    name: str = "semantic"

    # Model settings
    model_name: str = "paraphrase-MiniLM-L6-v2"
    max_seq_length: Optional[int] = None  # Use model default if None

    # Similarity settings
    threshold: float = 0.55  # Cosine similarity threshold
    similarity_metric: SimilarityMetric = SimilarityMetric.COSINE

    # Embedding options
    normalize_embeddings: bool = True
    use_gpu: bool = True  # Will fall back to CPU if GPU unavailable

    # Processing options
    embedding_batch_size: int = 32
    show_progress: bool = False

    # Result options
    include_similarity_scores: bool = True
    track_similar_pairs: bool = True

    # Performance
    performance: BasePerformanceConfig = field(
        default_factory=lambda: BasePerformanceConfig(batch_size=1000)
    )

    # Audit
    audit: BaseAuditConfig = field(
        default_factory=lambda: BaseAuditConfig(include_original_text=False)
    )

    def validate(self) -> List[str]:
        """Validate configuration values."""
        errors = super().validate()

        if not 0.0 < self.threshold <= 1.0:
            errors.append("threshold must be between 0.0 (exclusive) and 1.0 (inclusive)")

        if self.embedding_batch_size < 1:
            errors.append("embedding_batch_size must be at least 1")

        if self.max_seq_length is not None and self.max_seq_length < 1:
            errors.append("max_seq_length must be at least 1")

        return errors

    # =========================================================================
    # PRESETS
    # =========================================================================

    @classmethod
    def fast_preset(cls) -> 'SemanticConfig':
        """Fast semantic deduplication with smaller model."""
        return cls(
            name="fast",
            model_name="all-MiniLM-L6-v2",
            threshold=0.85,
            embedding_batch_size=64,
            performance=BasePerformanceConfig(batch_size=5000),
        )

    @classmethod
    def accurate_preset(cls) -> 'SemanticConfig':
        """High accuracy semantic deduplication with larger model."""
        return cls(
            name="accurate",
            model_name="all-mpnet-base-v2",
            threshold=0.9,
            embedding_batch_size=32,
        )

    @classmethod
    def strict_preset(cls) -> 'SemanticConfig':
        """Strict semantic deduplication (high threshold)."""
        return cls(
            name="strict",
            model_name="all-MiniLM-L6-v2",
            threshold=0.95,
        )

    @classmethod
    def multilingual_preset(cls) -> 'SemanticConfig':
        """Multilingual semantic deduplication."""
        return cls(
            name="multilingual",
            model_name="paraphrase-multilingual-MiniLM-L12-v2",
            threshold=0.85,
        )


@dataclass
class CascadeDeduplicationConfig:
    """
    Configuration for cascade deduplication: exact -> fuzzy -> semantic.

    Each stage gates the next — records resolved as duplicates by an earlier
    stage skip later stages entirely.

    Attributes:
        exact_enabled: Run Stage 1 (exact hash matching)
        fuzzy_enabled: Run Stage 2 (MinHash similarity)
        semantic_enabled: Run Stage 3 (embedding similarity)
        skip_fuzzy_if_exact_clean: Skip fuzzy if exact found no duplicates at all
        skip_semantic_if_fuzzy_confident: Skip semantic if fuzzy similarity
            was above this threshold for all matched pairs
        fuzzy_confidence_threshold: Fuzzy similarity above this is considered
            confident enough to skip semantic verification
        exact_config: Configuration for the exact deduplication stage
        fuzzy_config: Configuration for the fuzzy deduplication stage
        semantic_config: Configuration for the semantic deduplication stage
    """
    exact_enabled: bool = True
    fuzzy_enabled: bool = True
    semantic_enabled: bool = True
    skip_fuzzy_if_exact_clean: bool = False
    skip_semantic_if_fuzzy_confident: bool = True
    fuzzy_confidence_threshold: float = 0.95

    exact_config: Optional[DeduplicationConfig] = None
    fuzzy_config: Optional[MinHashConfig] = None
    semantic_config: Optional[SemanticConfig] = None

    def __post_init__(self):
        if self.exact_config is None:
            self.exact_config = DeduplicationConfig(hash_algorithm=HashAlgorithm.XXHASH)
        if self.fuzzy_config is None:
            self.fuzzy_config = MinHashConfig()
        if self.semantic_config is None:
            self.semantic_config = SemanticConfig()
