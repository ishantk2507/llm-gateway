"""Two-stage Hybrid Verifier (L1 deterministic constraints -> L2 neural verifier).

Runs ~1ms deterministic negation and numeric/version checks FIRST so hard
constraint flips (e.g., "Python 3.11" vs "Python 3.12", "mint julep" vs
"without mint") are rejected immediately without paying neural inference cost.
Pairs that pass hard constraints are then evaluated jointly by the configured
L2 backend (PyTorch Cross-Encoder or ONNX Runtime Cross-Encoder).
"""

from __future__ import annotations

from llm_gateway.cache.verifiers.base import CacheVerifier, VerificationResult
from llm_gateway.cache.verifiers.lexical import LexicalVerifier


class HybridVerifier:
    """Cascades L1 hard constraints into an L2 neural verifier."""

    supports_near_miss_promotion: bool = True

    def __init__(self, *, l1_guard: LexicalVerifier, l2_verifier: CacheVerifier) -> None:
        self._l1 = l1_guard
        self._l2 = l2_verifier
        self.name = f"hybrid({l1_guard.name}+{l2_verifier.name})"

    async def verify(
        self,
        stored_prompt: str,
        query_prompt: str,
        *,
        similarity: float | None = None,
    ) -> VerificationResult:
        if not stored_prompt or not query_prompt:
            return VerificationResult(allowed=True, backend=self.name)

        # Stage 1: ~1ms hard constraint gate (negations, years, versions, numbers)
        l1_result = await self._l1.verify(stored_prompt, query_prompt, similarity=similarity)
        if not l1_result.allowed:
            return VerificationResult(
                allowed=False,
                reason=l1_result.reason,
                backend=self.name,
            )

        # Stage 2: joint pairwise semantic verification (Cross-Encoder or ONNX)
        l2_result = await self._l2.verify(stored_prompt, query_prompt, similarity=similarity)
        return VerificationResult(
            allowed=l2_result.allowed,
            reason=l2_result.reason,
            score=l2_result.score,
            backend=self.name,
        )

    async def aclose(self) -> None:
        await self._l1.aclose()
        await self._l2.aclose()
