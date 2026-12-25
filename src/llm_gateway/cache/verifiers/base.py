"""Shared types and protocol for semantic-cache verifiers (ADR-0007)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


class VerifierBackend(StrEnum):
    """Toggleable verifier backends for testing and deployment."""

    NONE = "none"
    LEXICAL = "lexical"
    CROSS_ENCODER = "cross_encoder"
    ONNX = "onnx"


@dataclass(frozen=True)
class VerificationResult:
    """Outcome of verifying whether a cached prompt can answer a query."""

    allowed: bool
    reason: str | None = None
    score: float | None = None
    backend: str = "unknown"


class CacheVerifier(Protocol):
    """Async interface implemented by every L1/L2 semantic-cache verifier.

    ``supports_near_miss_promotion`` controls whether the verifier is also
    consulted in the ambiguous ``[near_miss_floor, similarity_threshold)`` band
    to recover true synonym paraphrases (True for neural cross-encoders,
    False for deterministic lexical guards).
    """

    name: str
    supports_near_miss_promotion: bool

    async def verify(
        self,
        stored_prompt: str,
        query_prompt: str,
        *,
        similarity: float | None = None,
    ) -> VerificationResult: ...

    async def aclose(self) -> None: ...
