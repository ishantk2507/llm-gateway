"""Backward-compatible re-export shim for ``llm_gateway.cache.verifiers``."""

from llm_gateway.cache.verifiers import (
    CacheVerifier,
    CrossEncoderVerifier,
    HybridVerifier,
    LexicalMode,
    LexicalVerifier,
    OnnxCrossEncoderVerifier,
    VerificationResult,
    VerifierBackend,
    build_verifier,
)
from llm_gateway.cache.verifiers.lexical import load_common_words

# Backward-compatible aliases
EquivalenceVerifier = LexicalVerifier
VerifierMode = LexicalMode

__all__ = [
    "CacheVerifier",
    "CrossEncoderVerifier",
    "EquivalenceVerifier",
    "HybridVerifier",
    "LexicalMode",
    "LexicalVerifier",
    "OnnxCrossEncoderVerifier",
    "VerificationResult",
    "VerifierBackend",
    "VerifierMode",
    "build_verifier",
    "load_common_words",
]
