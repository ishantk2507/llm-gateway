"""L2 PyTorch Cross-Encoder verifier using sentence-transformers.

Reads ``(stored_prompt, query_prompt)`` jointly with full cross-attention so
single-word semantic flips (e.g., "linked list" vs "doubly linked list") are
caught while legitimate synonym paraphrases can be promoted from the near-miss
band. Runs inside a dedicated ThreadPoolExecutor so CPU inference never blocks
FastAPI's async event loop.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from llm_gateway.cache.verifiers.base import VerificationResult


def _to_probability(raw_score: float) -> float:
    """Normalize logits or probabilities into [0, 1]."""
    if 0.0 <= raw_score <= 1.0:
        return float(raw_score)
    return 1.0 / (1.0 + math.exp(-float(raw_score)))


class CrossEncoderVerifier:
    """PyTorch sentence-transformers CrossEncoder verifier (L2)."""

    name: str = "cross_encoder"
    supports_near_miss_promotion: bool = True

    def __init__(
        self,
        model_name: str = "cross-encoder/quora-distilroberta-base",
        *,
        threshold: float = 0.75,
        threads: int = 2,
        scorer: Callable[[str, str], float] | None = None,
    ) -> None:
        self._model_name = model_name
        self._threshold = threshold
        self._executor = ThreadPoolExecutor(
            max_workers=threads, thread_name_prefix="ce-verifier"
        )
        self._scorer = scorer
        self._model: object | None = None

    def _load_model(self) -> object:
        if self._model is None:
            from sentence_transformers import CrossEncoder

            self._model = CrossEncoder(self._model_name)
        return self._model

    def _score_sync(self, stored_prompt: str, query_prompt: str) -> float:
        if self._scorer is not None:
            return _to_probability(float(self._scorer(stored_prompt, query_prompt)))
        model = self._load_model()
        raw = model.predict([(stored_prompt, query_prompt)])[0]  # type: ignore[attr-defined]
        # Handle 2-class logits (e.g., [not_duplicate, duplicate]) or scalar score
        if hasattr(raw, "__len__") and len(raw) >= 2:
            exp_vals = [math.exp(float(v)) for v in raw]
            return exp_vals[1] / sum(exp_vals)
        return _to_probability(float(raw))

    async def verify(
        self,
        stored_prompt: str,
        query_prompt: str,
        *,
        similarity: float | None = None,
    ) -> VerificationResult:
        if not stored_prompt or not query_prompt:
            return VerificationResult(allowed=True, backend=self.name)

        loop = asyncio.get_running_loop()
        prob = await loop.run_in_executor(
            self._executor, self._score_sync, stored_prompt, query_prompt
        )
        if prob >= self._threshold:
            return VerificationResult(allowed=True, score=round(prob, 4), backend=self.name)
        return VerificationResult(
            allowed=False,
            score=round(prob, 4),
            reason=f"cross_encoder_reject(score={prob:.3f}<{self._threshold:.2f})",
            backend=self.name,
        )

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False)
