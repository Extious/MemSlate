"""Backward-compatible re-export shim for MemSlate v1.0 reconciler & ingestion utilities."""

from __future__ import annotations

from memslate.ingestion import chunk_prose_or_markdown as chunk_text
from memslate.reconciler import CandidateFact as ExtractedFact
from memslate.reconciler import MemoryReconciler as ExtractionService

__all__ = ["ExtractedFact", "ExtractionService", "chunk_text"]
