"""L2 PyTorch Cross-Encoder verifier using sentence-transformers.

Reads ``(stored_prompt, query_prompt)`` jointly with full cross-attention so
single-word semantic flips are caught while legitimate synonym paraphrases can
be promoted from the near-miss band. Runs inside a dedicated ThreadPoolExecutor
so CPU inference never blocks FastAPI's async event loop.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

from llm_gateway.cache.verifiers.base import VerificationResult


def _to_probability(raw_score: float) -> float:
    """Monotonically clamp finite scores into [0.0, 1.0].

    Raises ValueError on non-finite inputs (NaN / +/-inf) so corrupted scorer
    outputs are explicitly rejected by callers instead of leaking silently.
    """
    val = float(raw_score)
    if not math.isfinite(val):
        raise ValueError(f"non-finite cross-encoder score: {raw_score!r}")
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def _stable_softmax_positive(logits: list[float]) -> float:
    """Numerically stable max-shifted softmax for 2-class cross-encoder logits."""
    vals = [float(v) for v in logits]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"non-finite cross-encoder logits: {logits!r}")
    if (
        len(vals) == 2
        and all(0.0 <= v <= 1.0 for v in vals)
        and abs((vals[0] + vals[1]) - 1.0) < 1e-3
    ):
        return vals[1]
    m = max(vals)
    exps = [math.exp(max(-500.0, v - m)) for v in vals]
    total = sum(exps)
    if total == 0.0:
        return 0.0
    return exps[1] / total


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
        self._executor = ThreadPoolExecutor(max_workers=threads, thread_name_prefix="ce-verifier")
        self._scorer = scorer
        self._model: object | None = None

    def _load_model(self) -> object:
        if self._model is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError as exc:
                raise RuntimeError(
                    "CrossEncoderVerifier requires sentence-transformers — run `uv sync`"
                ) from exc

            self._model = CrossEncoder(self._model_name)
        return self._model

    def _score_sync(self, stored_prompt: str, query_prompt: str) -> float:
        if self._scorer is not None:
            return _to_probability(float(self._scorer(stored_prompt, query_prompt)))
        model = self._load_model()
        raw = model.predict([(stored_prompt, query_prompt)])[0]  # type: ignore[attr-defined]
        if hasattr(raw, "__len__") and len(raw) >= 2:
            return _stable_softmax_positive([float(v) for v in raw])
        return _to_probability(float(raw))

    async def verify(
        self,
        stored_prompt: str,
        query_prompt: str,
        *,
        similarity: float | None = None,
    ) -> VerificationResult:
        if not query_prompt or not query_prompt.strip():
            return VerificationResult(
                allowed=False, reason="cross_encoder_reject(empty_query)", backend=self.name
            )
        if stored_prompt == "":
            return VerificationResult(allowed=True, backend=self.name)
        if not stored_prompt.strip():
            return VerificationResult(
                allowed=False,
                reason="cross_encoder_reject(empty_stored_prompt)",
                backend=self.name,
            )

        loop = asyncio.get_running_loop()
        try:
            prob = await loop.run_in_executor(
                self._executor, self._score_sync, stored_prompt, query_prompt
            )
        except ValueError as exc:
            return VerificationResult(
                allowed=False,
                score=None,
                reason=f"cross_encoder_reject({exc})",
                backend=self.name,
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
