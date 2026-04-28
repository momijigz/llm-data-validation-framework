"""Cascade deduplication: exact -> fuzzy -> semantic with gating logic."""

import logging
from typing import Dict, Any, List, Tuple, Optional

from validation.deduplication.config import (
    CascadeDeduplicationConfig,
)
from validation.deduplication.models import (
    DuplicateRecord,
    DeduplicationResult,
    DeduplicationBatchResult,
)
from validation.deduplication.detectors.exact import ExactDeduplicator
from validation.deduplication.detectors.fuzzy import MinHashDeduplicator
from validation.deduplication.detectors.semantic import SemanticDeduplicator

logger = logging.getLogger(__name__)


class CascadeDeduplicator:
    """
    3-stage cascade deduplication with exact gating.

    Flow:
        Stage 1 (Exact): Hash-based matching (<1ms per record)
          - Duplicates found here are FINAL — skip later stages.
          - Non-duplicates pass to Stage 2.

        Stage 2 (Fuzzy): MinHash Jaccard similarity (~10ms per record)
          - Duplicates found here are FINAL.
          - Gate: if skip_semantic_if_fuzzy_confident and all matches
            exceeded fuzzy_confidence_threshold, skip Stage 3.

        Stage 3 (Semantic): SBERT embedding similarity (~100ms per record)
          - Final arbiter for remaining unresolved records.

    Each stage only processes records not yet resolved by earlier stages.
    """

    def __init__(self, config: CascadeDeduplicationConfig = None):
        self.config = config or CascadeDeduplicationConfig()

        self._exact: Optional[ExactDeduplicator] = None
        self._fuzzy: Optional[MinHashDeduplicator] = None
        self._semantic: Optional[SemanticDeduplicator] = None

        self._stats: Dict[str, Any] = self._default_stats()

        # Initialize enabled stages
        if self.config.exact_enabled:
            self._exact = ExactDeduplicator(self.config.exact_config)
        if self.config.fuzzy_enabled:
            self._fuzzy = MinHashDeduplicator(self.config.fuzzy_config)
        if self.config.semantic_enabled:
            self._semantic = self._init_semantic()

    def _init_semantic(self) -> Optional[SemanticDeduplicator]:
        """Lazy-safe initialization of semantic detector."""
        try:
            return SemanticDeduplicator(self.config.semantic_config)
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Semantic stage disabled in cascade."
            )
            return None

    def _default_stats(self) -> Dict[str, Any]:
        return {
            'texts_processed': 0,
            'unique_count': 0,
            'duplicate_count': 0,
            'stage1_exact_duplicates': 0,
            'stage2_fuzzy_duplicates': 0,
            'stage3_semantic_duplicates': 0,
            'stage2_skipped': False,
            'stage3_skipped': False,
        }

    # =========================================================================
    # GATING LOGIC
    # =========================================================================

    def _should_run_fuzzy(self, exact_result: DeduplicationBatchResult) -> bool:
        """Determine whether to run fuzzy stage after exact."""
        if not self._fuzzy:
            return False
        if self.config.skip_fuzzy_if_exact_clean and exact_result.result.duplicate_records == 0:
            return False
        return True

    def _should_run_semantic(
        self,
        fuzzy_result: Optional[DeduplicationBatchResult],
        fuzzy_ran: bool,
        unresolved_count: int,
    ) -> bool:
        """Determine whether to run semantic stage after fuzzy."""
        if not self._semantic:
            return False
        if unresolved_count == 0:
            return False
        if not fuzzy_ran:
            return True
        if not self.config.skip_semantic_if_fuzzy_confident:
            return True
        # Skip semantic if every pair fuzzy resolved was above the confidence threshold.
        # (unique_records == 0 is never reachable: fuzzy always keeps at least one
        # canonical record, so we check pair confidence directly instead.)
        if fuzzy_result and hasattr(self._fuzzy, '_similar_pairs'):
            pairs = self._fuzzy._similar_pairs
            if pairs and all(
                p.similarity >= self.config.fuzzy_confidence_threshold
                for p in pairs
            ):
                return False
        return True

    # =========================================================================
    # BATCH PROCESSING
    # =========================================================================

    def process_batch(
        self,
        records: List[Tuple[str, str]],
        reset_index: bool = True,
    ) -> DeduplicationBatchResult:
        """
        Process records through the cascade: exact -> fuzzy -> semantic.

        Each stage only receives records not yet resolved by prior stages.
        A record resolved as duplicate at any stage is final.

        Args:
            records: List of (record_id, text) tuples
            reset_index: Whether to reset all stage indices

        Returns:
            Merged DeduplicationBatchResult across all stages
        """
        self._stats = self._default_stats()
        self._stats['texts_processed'] = len(records)

        # Build lookup for passing unresolved records between stages
        record_map: Dict[str, str] = {rid: text for rid, text in records}
        all_ids = [rid for rid, _ in records]

        # Accumulators
        final_duplicates: Dict[str, DuplicateRecord] = {}
        resolved_ids: set = set()  # IDs resolved as duplicates
        kept_ids: List[str] = []
        removed_ids: List[str] = []
        hash_to_ids: Dict[str, List[str]] = {}
        stage_info: Dict[str, str] = {}  # record_id -> stage that resolved it

        # ── Stage 1: Exact ──────────────────────────────────────────────
        if self._exact:
            exact_result = self._exact.process_batch(records, reset_index=reset_index)
            for dup in exact_result.result.duplicates:
                final_duplicates[dup.record_id] = dup
                if dup.is_duplicate:
                    resolved_ids.add(dup.record_id)
                    stage_info[dup.record_id] = 'exact'
            hash_to_ids.update(exact_result.hash_to_ids)
            self._stats['stage1_exact_duplicates'] = len(exact_result.removed_ids)
        else:
            exact_result = None

        # ── Stage 2: Fuzzy ──────────────────────────────────────────────
        fuzzy_ran = False
        fuzzy_result = None
        if exact_result and self._should_run_fuzzy(exact_result):
            unresolved = [
                (rid, record_map[rid]) for rid in all_ids
                if rid not in resolved_ids and rid in record_map
            ]
            if unresolved:
                fuzzy_ran = True
                fuzzy_result = self._fuzzy.process_batch(unresolved, reset_index=reset_index)
                for dup in fuzzy_result.result.duplicates:
                    if dup.is_duplicate:
                        resolved_ids.add(dup.record_id)
                        stage_info[dup.record_id] = 'fuzzy'
                        # Update the record in final_duplicates
                        final_duplicates[dup.record_id] = dup
                self._stats['stage2_fuzzy_duplicates'] = len(fuzzy_result.removed_ids)
        elif not self._exact:
            # No exact stage — run fuzzy on everything
            if self._fuzzy:
                fuzzy_ran = True
                fuzzy_result = self._fuzzy.process_batch(records, reset_index=reset_index)
                for dup in fuzzy_result.result.duplicates:
                    final_duplicates[dup.record_id] = dup
                    if dup.is_duplicate:
                        resolved_ids.add(dup.record_id)
                        stage_info[dup.record_id] = 'fuzzy'
                self._stats['stage2_fuzzy_duplicates'] = len(fuzzy_result.removed_ids)

        if not fuzzy_ran:
            self._stats['stage2_skipped'] = True

        # ── Stage 3: Semantic ───────────────────────────────────────────
        semantic_ran = False
        unresolved = [
            (rid, record_map[rid]) for rid in all_ids
            if rid not in resolved_ids and rid in record_map
        ]
        if self._should_run_semantic(fuzzy_result, fuzzy_ran, len(unresolved)):
            if unresolved:
                semantic_ran = True
                semantic_result = self._semantic.process_batch(unresolved, reset_index=reset_index)
                for dup in semantic_result.result.duplicates:
                    if dup.is_duplicate:
                        resolved_ids.add(dup.record_id)
                        stage_info[dup.record_id] = 'semantic'
                        final_duplicates[dup.record_id] = dup
                self._stats['stage3_semantic_duplicates'] = len(semantic_result.removed_ids)

        if not semantic_ran:
            self._stats['stage3_skipped'] = True

        # ── Merge results ───────────────────────────────────────────────
        merged_duplicates: List[DuplicateRecord] = []
        for rid in all_ids:
            if rid in final_duplicates:
                merged_duplicates.append(final_duplicates[rid])
            else:
                # Record was never processed or not a duplicate
                merged_duplicates.append(DuplicateRecord(
                    record_id=rid,
                    content_hash="",
                    is_duplicate=False,
                ))

            if rid in resolved_ids:
                removed_ids.append(rid)
            else:
                kept_ids.append(rid)

        self._stats['unique_count'] = len(kept_ids)
        self._stats['duplicate_count'] = len(removed_ids)
        self._stats['stage_resolutions'] = {
            rid: stage for rid, stage in stage_info.items()
        }

        result = DeduplicationResult(
            total_records=len(records),
            unique_records=len(kept_ids),
            duplicate_records=len(removed_ids),
            duplicates=merged_duplicates,
            stats=self.get_stats(),
        )

        return DeduplicationBatchResult(
            result=result,
            kept_ids=kept_ids,
            removed_ids=removed_ids,
            hash_to_ids=hash_to_ids,
        )

    # =========================================================================
    # STATISTICS
    # =========================================================================

    def get_stats(self) -> Dict[str, Any]:
        """Get cascade statistics."""
        return self._stats.copy()

    def reset_index(self) -> None:
        """Reset all stage indices."""
        if self._exact:
            self._exact.reset_index()
        if self._fuzzy:
            self._fuzzy.reset_index()
        if self._semantic:
            self._semantic.reset_index()
        self._stats = self._default_stats()
