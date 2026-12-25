"""Pluggable semantic-cache verifiers and factory toggle.

Switch verifiers via ``CacheSettings.verifier_backend`` (env var
``GW_CACHE__VERIFIER_BACKEND``) or ``create_app(verifier_backend=...)``:

- ``none``          — Baseline cosine similarity only (no verification)
- ``lexical``       — L1 deterministic negation, numeric, and rare-word guard (~1ms)
- ``cross_encoder`` — L1 hard constraints + L2 PyTorch Cross-Encoder
- ``onnx``          — L1 hard constraints + L2 ONNX Runtime Cross-Encoder
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

from llm_gateway.cache.verifiers.base import CacheVerifier, VerificationResult, VerifierBackend
from llm_gateway.cache.verifiers.cross_encoder import CrossEncoderVerifier
from llm_gateway.cache.verifiers.hybrid import HybridVerifier
from llm_gateway.cache.verifiers.lexical import LexicalMode, LexicalVerifier
from llm_gateway.cache.verifiers.onnx import OnnxCrossEncoderVerifier

if TYPE_CHECKING:
    from llm_gateway.config import CacheSettings


def build_verifier(
    settings: CacheSettings,
    *,
    backend_override: VerifierBackend | str | None = None,
    scorer: Callable[[str, str], float] | None = None,
) -> CacheVerifier | None:
    """Instantiate the active verifier backend from settings or test override."""
    if not settings.verifier_enabled and backend_override is None:
        return None

    raw_backend = backend_override if backend_override is not None else settings.verifier_backend
    backend = VerifierBackend(str(raw_backend).lower())

    if backend is VerifierBackend.NONE:
        return None

    if backend is VerifierBackend.LEXICAL:
        return LexicalVerifier(
            mode=settings.verifier_mode,  # type: ignore[arg-type]
            corpus_path=settings.verifier_corpus_path,
        )

    # Neural L2 backends are always fronted by ~1ms L1 hard constraints
    # (negations + numbers/years) so constraint flips fail fast.
    l1_constraints = LexicalVerifier(mode="constraints_only")

    if backend is VerifierBackend.CROSS_ENCODER:
        l2 = CrossEncoderVerifier(
            model_name=settings.cross_encoder_model,
            threshold=settings.cross_encoder_threshold,
            threads=settings.verifier_threads,
            scorer=scorer,
        )
        return HybridVerifier(l1_guard=l1_constraints, l2_verifier=l2)

    if backend is VerifierBackend.ONNX:
        l2 = OnnxCrossEncoderVerifier(
            model_id_or_path=settings.onnx_model_id,
            onnx_filename=settings.onnx_filename,
            threshold=settings.onnx_threshold,
            threads=settings.verifier_threads,
            scorer=scorer,
        )
        return HybridVerifier(l1_guard=l1_constraints, l2_verifier=l2)

    raise ValueError(f"unsupported verifier backend: {raw_backend!r}")


__all__ = [
    "CacheVerifier",
    "CrossEncoderVerifier",
    "HybridVerifier",
    "LexicalMode",
    "LexicalVerifier",
    "OnnxCrossEncoderVerifier",
    "VerificationResult",
    "VerifierBackend",
    "build_verifier",
]
