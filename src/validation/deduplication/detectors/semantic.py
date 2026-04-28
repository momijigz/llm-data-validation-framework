"""Semantic deduplication using Sentence-BERT embeddings."""

import logging
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass

import numpy as np

from validation.deduplication.config import (
    SemanticConfig,
    SimilarityMetric,
)
from validation.deduplication.models import (
    DuplicateRecord,
    DeduplicationResult,
    DeduplicationBatchResult,
)

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingRecord:
    """Represents an embedded document."""
    record_id: str
    embedding: np.ndarray
    text_length: int = 0


@dataclass
class SimilarPair:
    """Represents a pair of semantically similar documents."""
    id1: str
    id2: str
    similarity: float


class SemanticDeduplicator:
    """Semantic duplicate detection using Sentence-BERT embeddings."""

    def __init__(self, config: SemanticConfig = None):
        self.config = config or SemanticConfig()
        self._stats: Dict[str, Any] = {}

        # Lazy load the model
        self._model = None
        self._model_loaded = False

        # Embedding storage: record_id -> EmbeddingRecord
        self._embeddings: Dict[str, EmbeddingRecord] = {}

        # Embedding matrix for efficient batch similarity
        self._embedding_matrix: Optional[np.ndarray] = None
        self._id_to_index: Dict[str, int] = {}
        self._index_to_id: Dict[int, str] = {}

        # Similar pairs found
        self._similar_pairs: List[SimilarPair] = []

        self._reset_stats()

    def _load_model(self) -> None:
        if self._model_loaded:
            return

        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "sentence-transformers is required for semantic deduplication. "
                "Install with: pip install sentence-transformers"
            )

        logger.info(f"Loading model: {self.config.model_name}")

        # Determine device
        device = None
        if self.config.use_gpu:
            try:
                import torch
                if torch.cuda.is_available():
                    device = "cuda"
                    logger.info("Using GPU for embeddings")
                else:
                    device = "cpu"
                    logger.info("GPU not available, using CPU")
            except ImportError:
                device = "cpu"
                logger.info("PyTorch not available with CUDA, using CPU")
        else:
            device = "cpu"

        self._model = SentenceTransformer(
            self.config.model_name,
            device=device,
        )

        # Set max sequence length if specified
        if self.config.max_seq_length is not None:
            self._model.max_seq_length = self.config.max_seq_length

        self._model_loaded = True
        logger.info(
            f"Model loaded: {self.config.model_name} "
            f"(dim={self._model.get_sentence_embedding_dimension()})"
        )

    def encode(self, texts: Union[str, List[str]], show_progress: Optional[bool] = None) -> np.ndarray:
        """Encode texts into embeddings."""
        self._load_model()

        if isinstance(texts, str):
            texts = [texts]

        show_progress = show_progress if show_progress is not None else self.config.show_progress

        embeddings = self._model.encode(
            texts,
            batch_size=self.config.embedding_batch_size,
            show_progress_bar=show_progress,
            normalize_embeddings=self.config.normalize_embeddings,
            convert_to_numpy=True,
        )

        return embeddings

    def compute_similarity(self, text1: str, text2: str) -> float:
        """Compute semantic similarity between two texts."""
        embeddings = self.encode([text1, text2])
        return self._compute_similarity_from_embeddings(embeddings[0], embeddings[1])

    def _compute_similarity_from_embeddings(self, emb1: np.ndarray, emb2: np.ndarray) -> float:
        """Compute similarity between two embeddings."""
        metric = self.config.similarity_metric

        if metric == SimilarityMetric.COSINE:
            # Cosine similarity
            if self.config.normalize_embeddings:
                # Already normalized, just dot product
                return float(np.dot(emb1, emb2))
            else:
                norm1 = np.linalg.norm(emb1)
                norm2 = np.linalg.norm(emb2)
                if norm1 == 0 or norm2 == 0:
                    return 0.0
                return float(np.dot(emb1, emb2) / (norm1 * norm2))

        elif metric == SimilarityMetric.DOT_PRODUCT:
            return float(np.dot(emb1, emb2))

        elif metric == SimilarityMetric.EUCLIDEAN:
            # Convert Euclidean distance to similarity (1 / (1 + distance))
            distance = np.linalg.norm(emb1 - emb2)
            return float(1.0 / (1.0 + distance))

        else:
            # Default to cosine
            return float(np.dot(emb1, emb2))

    def _compute_similarity_matrix(self, embeddings: np.ndarray) -> np.ndarray:
        """Compute pairwise similarity matrix for embeddings."""
        metric = self.config.similarity_metric

        if metric == SimilarityMetric.COSINE:
            if self.config.normalize_embeddings:
                # Already normalized, just matrix multiplication
                return np.dot(embeddings, embeddings.T)
            else:
                # Normalize then multiply
                norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
                norms[norms == 0] = 1  # Avoid division by zero
                normalized = embeddings / norms
                return np.dot(normalized, normalized.T)

        elif metric == SimilarityMetric.DOT_PRODUCT:
            return np.dot(embeddings, embeddings.T)

        elif metric == SimilarityMetric.EUCLIDEAN:
            # Compute pairwise Euclidean distances and convert to similarity
            # Using ||a-b||^2 = ||a||^2 + ||b||^2 - 2*a.b
            sq_norms = np.sum(embeddings ** 2, axis=1)
            distances_sq = sq_norms[:, np.newaxis] + sq_norms[np.newaxis, :] - 2 * np.dot(embeddings, embeddings.T)
            distances_sq = np.maximum(distances_sq, 0)  # Handle numerical errors
            distances = np.sqrt(distances_sq)
            return 1.0 / (1.0 + distances)

        else:
            return np.dot(embeddings, embeddings.T)

    def add_to_index(self, record_id: str, text: str) -> EmbeddingRecord:
        """Add a document to the embedding index."""
        embedding = self.encode(text)[0]

        record = EmbeddingRecord(
            record_id=record_id,
            embedding=embedding,
            text_length=len(text),
        )
        self._embeddings[record_id] = record

        # Update the index mapping
        idx = len(self._id_to_index)
        self._id_to_index[record_id] = idx
        self._index_to_id[idx] = record_id

        # Invalidate the matrix cache
        self._embedding_matrix = None

        return record

    def _build_embedding_matrix(self) -> np.ndarray:
        """Build embedding matrix from stored embeddings."""
        if self._embedding_matrix is not None:
            return self._embedding_matrix

        if not self._embeddings:
            return np.array([])

        # Build matrix in index order
        embeddings_list = []
        for idx in range(len(self._index_to_id)):
            record_id = self._index_to_id[idx]
            embeddings_list.append(self._embeddings[record_id].embedding)

        self._embedding_matrix = np.vstack(embeddings_list)
        return self._embedding_matrix

    def find_similar(self, text: str, top_k: int = 10, exclude_id: Optional[str] = None) -> List[Tuple[str, float]]:
        """Find documents most similar to the query text."""
        if not self._embeddings:
            return []

        query_embedding = self.encode(text)[0]
        matrix = self._build_embedding_matrix()

        # Compute similarities
        if self.config.similarity_metric == SimilarityMetric.COSINE:
            if self.config.normalize_embeddings:
                similarities = np.dot(matrix, query_embedding)
            else:
                query_norm = np.linalg.norm(query_embedding)
                if query_norm == 0:
                    return []
                matrix_norms = np.linalg.norm(matrix, axis=1)
                matrix_norms[matrix_norms == 0] = 1
                similarities = np.dot(matrix, query_embedding) / (matrix_norms * query_norm)

        elif self.config.similarity_metric == SimilarityMetric.DOT_PRODUCT:
            similarities = np.dot(matrix, query_embedding)

        elif self.config.similarity_metric == SimilarityMetric.EUCLIDEAN:
            distances = np.linalg.norm(matrix - query_embedding, axis=1)
            similarities = 1.0 / (1.0 + distances)

        else:
            similarities = np.dot(matrix, query_embedding)

        # Get top-k indices
        top_indices = np.argsort(similarities)[::-1]

        results = []
        for idx in top_indices:
            record_id = self._index_to_id[idx]
            if exclude_id and record_id == exclude_id:
                continue

            sim = float(similarities[idx])
            if sim >= self.config.threshold:
                results.append((record_id, sim))

            if len(results) >= top_k:
                break

        return results

    def process_batch(self, records: List[Tuple[str, str]], reset_index: bool = True) -> DeduplicationBatchResult:
        """Process batch of records for semantic deduplication."""
        if reset_index:
            self.reset_index()

        if not records:
            return DeduplicationBatchResult(
                result=DeduplicationResult(
                    total_records=0,
                    unique_records=0,
                    duplicate_records=0,
                    duplicates=[],
                    stats=self.get_stats(),
                ),
                kept_ids=[],
                removed_ids=[],
                hash_to_ids={},
            )

        # Extract texts and compute all embeddings at once (more efficient)
        record_ids = [r[0] for r in records]
        texts = [r[1] for r in records]

        # Filter empty texts
        valid_indices = [i for i, t in enumerate(texts) if t]
        valid_record_ids = [record_ids[i] for i in valid_indices]
        valid_texts = [texts[i] for i in valid_indices]

        if not valid_texts:
            return DeduplicationBatchResult(
                result=DeduplicationResult(
                    total_records=len(records),
                    unique_records=0,
                    duplicate_records=0,
                    duplicates=[],
                    stats=self.get_stats(),
                ),
                kept_ids=[],
                removed_ids=[],
                hash_to_ids={},
            )

        logger.info(f"Computing embeddings for {len(valid_texts)} texts...")
        embeddings = self.encode(valid_texts, show_progress=self.config.show_progress)

        # Store embeddings
        for i, (record_id, text) in enumerate(zip(valid_record_ids, valid_texts)):
            record = EmbeddingRecord(
                record_id=record_id,
                embedding=embeddings[i],
                text_length=len(text),
            )
            self._embeddings[record_id] = record
            self._id_to_index[record_id] = i
            self._index_to_id[i] = record_id

        self._embedding_matrix = embeddings
        self._stats['texts_processed'] = len(valid_texts)

        # Compute similarity matrix
        logger.info("Computing similarity matrix...")
        similarity_matrix = self._compute_similarity_matrix(embeddings)

        # Find duplicates using similarity matrix
        duplicates: List[DuplicateRecord] = []
        kept_ids: List[str] = []
        removed_ids: List[str] = []
        hash_to_ids: Dict[str, List[str]] = {}
        self._similar_pairs = []

        # Track which records have been marked as duplicates
        is_duplicate = [False] * len(valid_record_ids)

        for i in range(len(valid_record_ids)):
            if is_duplicate[i]:
                continue

            record_id = valid_record_ids[i]

            # Find similar records (only look at later records to avoid double-counting)
            original_id = None
            best_similarity = 0.0

            for j in range(i):
                if is_duplicate[j]:
                    continue

                sim = float(similarity_matrix[i, j])
                if sim >= self.config.threshold:
                    if self.config.track_similar_pairs:
                        self._similar_pairs.append(SimilarPair(
                            id1=valid_record_ids[j],
                            id2=record_id,
                            similarity=sim,
                        ))

                    if sim > best_similarity:
                        best_similarity = sim
                        original_id = valid_record_ids[j]

            if original_id is not None:
                # This is a duplicate
                is_duplicate[i] = True
                removed_ids.append(record_id)
                self._stats['duplicate_count'] += 1
            else:
                kept_ids.append(record_id)
                self._stats['unique_count'] += 1

            # Create a pseudo-hash for grouping (using embedding hash)
            emb_hash = str(hash(embeddings[i].tobytes()))
            if emb_hash not in hash_to_ids:
                hash_to_ids[emb_hash] = []
            hash_to_ids[emb_hash].append(record_id)

            record = DuplicateRecord(
                record_id=record_id,
                content_hash=emb_hash if self.config.include_similarity_scores else "",
                is_duplicate=(original_id is not None),
                original_id=original_id,
                occurrence_count=0,  # Will be updated in second pass below
                text_preview=valid_texts[i][:100] if self.config.audit.include_context else None,
                similarity_score=best_similarity if original_id is not None else None,
            )
            duplicates.append(record)

        # Second pass: compute occurrence_count as the size of each duplicate group
        group_counts: Dict[str, int] = {}
        for record in duplicates:
            root = record.original_id if record.original_id else record.record_id
            group_counts[root] = group_counts.get(root, 0) + 1
        for record in duplicates:
            root = record.original_id if record.original_id else record.record_id
            record.occurrence_count = group_counts[root]

        result = DeduplicationResult(
            total_records=len(records),
            unique_records=len(kept_ids),
            duplicate_records=len(removed_ids),
            duplicates=duplicates,
            stats=self.get_stats(),
        )

        return DeduplicationBatchResult(
            result=result,
            kept_ids=kept_ids,
            removed_ids=removed_ids,
            hash_to_ids=hash_to_ids,
        )

    def process(self, text: str) -> DeduplicationResult:
        """Process single text for semantic deduplication."""
        self._stats['texts_processed'] += 1

        if not text:
            return DeduplicationResult(
                total_records=1,
                unique_records=1,
                duplicate_records=0,
                duplicates=[],
                stats=self.get_stats(),
            )

        similar = self.find_similar(text)
        is_duplicate = len(similar) > 0
        original_id = similar[0][0] if similar else None

        if is_duplicate:
            self._stats['duplicate_count'] += 1
        else:
            self._stats['unique_count'] += 1

        embedding = self.encode(text)[0]
        emb_hash = str(hash(embedding.tobytes()))

        record = DuplicateRecord(
            record_id=f"record_{self._stats['texts_processed']}",
            content_hash=emb_hash,
            is_duplicate=is_duplicate,
            original_id=original_id,
            occurrence_count=1,
            text_preview=text[:100] if self.config.audit.include_context else None,
        )

        return DeduplicationResult(
            total_records=1,
            unique_records=0 if is_duplicate else 1,
            duplicate_records=1 if is_duplicate else 0,
            duplicates=[record],
            stats=self.get_stats(),
        )

    def is_duplicate(self, text: str) -> bool:
        """Quick check if text is semantically similar to any indexed document."""
        if not text:
            return False
        similar = self.find_similar(text, top_k=1)
        return len(similar) > 0

    def reset_index(self) -> None:
        """Clear the embedding index."""
        self._embeddings.clear()
        self._embedding_matrix = None
        self._id_to_index.clear()
        self._index_to_id.clear()
        self._similar_pairs.clear()
        self._reset_stats()

    def get_index_size(self) -> int:
        """Get number of documents in index."""
        return len(self._embeddings)

    def get_similar_pairs(self) -> List[SimilarPair]:
        """Get all similar pairs found during processing."""
        return self._similar_pairs.copy()

    def get_embedding(self, record_id: str) -> Optional[np.ndarray]:
        """Get embedding for a record."""
        return self._embeddings[record_id].embedding if record_id in self._embeddings else None

    def deduplicate_texts(self, texts: list) -> Dict[str, Any]:
        """Simple interface for semantic deduplication of text list."""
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
            'similar_pairs': [
                {
                    'id1': int(p.id1),
                    'id2': int(p.id2),
                    'similarity': round(p.similarity, 3),
                }
                for p in self._similar_pairs
            ],
        }

    def find_duplicates(self, texts: list) -> List[Dict[str, Any]]:
        """Find all semantically similar pairs in a list of texts."""
        records = [(str(i), text) for i, text in enumerate(texts)]
        self.process_batch(records)

        return [
            {
                'indices': (int(p.id1), int(p.id2)),
                'similarity': round(p.similarity, 3),
                'text1_preview': texts[int(p.id1)][:50],
                'text2_preview': texts[int(p.id2)][:50],
            }
            for p in self._similar_pairs
        ]

    def get_embedding_dimension(self) -> int:
        """Get the embedding dimension of the model."""
        self._load_model()
        return self._model.get_sentence_embedding_dimension()

    def _reset_stats(self) -> None:
        self._stats = {
            'texts_processed': 0,
            'unique_count': 0,
            'duplicate_count': 0,
            'index_size': 0,
            'similar_pairs_found': 0,
        }

    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics."""
        stats = self._stats.copy()
        stats['index_size'] = self.get_index_size()
        stats['similar_pairs_found'] = len(self._similar_pairs)
        stats['model_name'] = self.config.model_name
        stats['threshold'] = self.config.threshold
        stats['similarity_metric'] = self.config.similarity_metric.value
        if self._model_loaded:
            stats['embedding_dim'] = self._model.get_sentence_embedding_dimension()
        return stats
