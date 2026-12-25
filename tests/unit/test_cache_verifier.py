"""Unit tests for modular semantic-cache verifiers and the backend toggle."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

from llm_gateway.cache.verifiers import (
    CrossEncoderVerifier,
    HybridVerifier,
    LexicalVerifier,
    OnnxCrossEncoderVerifier,
    VerifierBackend,
    build_verifier,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "evals" / "golden_set.jsonl"
CACHE_GOLDEN_PATH = REPO_ROOT / "evals" / "cache_golden_set.jsonl"


@dataclass
class _StubCacheSettings:
    verifier_enabled: bool = True
    verifier_backend: str = "lexical"
    verifier_mode: str = "rare_word_and_constraints"
    verifier_corpus_path: Path = CORPUS_PATH
    cross_encoder_model: str = "cross-encoder/quora-distilroberta-base"
    cross_encoder_threshold: float = 0.75
    onnx_model_id: str = "GPTCache/albert-duplicate-onnx"
    onnx_filename: str = "model.onnx"
    onnx_threshold: float = 0.75
    verifier_threads: int = 1


@pytest.fixture(scope="module")
def verifier() -> LexicalVerifier:
    return LexicalVerifier(mode="rare_word_and_constraints", corpus_path=CORPUS_PATH)


def test_blocks_adr0007_founding_incident_both_directions(verifier: LexicalVerifier):
    linked = "Write a Python function that reverses a linked list."
    doubly = "Write a Python function that reverses a doubly linked list."
    typo = "Write a Python function that reverses a doubely linked list."

    r1 = verifier.verify_sync(linked, doubly)
    assert not r1.allowed
    assert r1.reason and "doubly" in r1.reason

    r2 = verifier.verify_sync(doubly, linked)
    assert not r2.allowed
    assert r2.reason and "doubly" in r2.reason

    r3 = verifier.verify_sync(linked, typo)
    assert not r3.allowed
    assert r3.reason and "doubely" in r3.reason


def test_constraints_only_misses_founding_incident_as_adr0007_predicted():
    constraints_only = LexicalVerifier(mode="constraints_only", corpus_path=CORPUS_PATH)
    res = constraints_only.verify_sync(
        "Write a Python function that reverses a linked list.",
        "Write a Python function that reverses a doubly linked list.",
    )
    assert res.allowed


@pytest.mark.parametrize(
    "stored,query,expected_tag",
    [
        ("How do I make a mint julep?", "How do I make a julep without mint?", "negation_mismatch"),
        ("What changed in Python 3.11?", "What changed in Python 3.12?", "numeric_mismatch"),
        ("Top AI breakthroughs in 2023", "Top AI breakthroughs in 2024", "numeric_mismatch"),
        (
            "Write a function to reverse a list in Python.",
            "Write a function to reverse a string in Python.",
            "rare_word_mismatch",
        ),
        ("What is the capital of France?", "What is the capital of Georgia?", "rare_word_mismatch"),
    ],
)
def test_blocks_adversarial_flips(
    verifier: LexicalVerifier, stored: str, query: str, expected_tag: str
):
    res = verifier.verify_sync(stored, query)
    assert not res.allowed
    assert res.reason is not None and expected_tag in res.reason


@pytest.mark.parametrize(
    "stored,query",
    [
        ("What is the capital of France?", "What's the capital of France?"),
        (
            "Explain the circuit breaker pattern in distributed systems.",
            "Can you explain how the circuit breaker pattern works in distributed systems?",
        ),
        ("How do I reverse a list in Python?", "In Python, how can I reverse a list?"),
        ("What are the health benefits of running?", "Tell me the health benefits of running."),
        ("What changed in Python 3.12?", "Can you tell me what changed in Python 3.12?"),
        (
            "How do I make a julep without mint?",
            "Can you tell me how to make a julep without mint?",
        ),
    ],
)
def test_allows_legitimate_paraphrases(verifier: LexicalVerifier, stored: str, query: str):
    res = verifier.verify_sync(stored, query)
    assert res.allowed, f"unexpected block: {res.reason}"


def test_fails_open_on_empty_legacy_prompt_text(verifier: LexicalVerifier):
    assert verifier.verify_sync(
        "", "Write a Python function that reverses a doubly linked list."
    ).allowed


def test_zero_false_positives_on_golden_adversarial_set(verifier: LexicalVerifier):
    pairs = [
        json.loads(line)
        for line in CACHE_GOLDEN_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    adversarials = [p for p in pairs if not p["equivalent"]]
    assert len(adversarials) >= 30

    false_positives = []
    for p in adversarials:
        verdict = verifier.verify_sync(p["stored"], p["query"])
        if verdict.allowed:
            false_positives.append(p)
    assert not false_positives, f"L1 verifier allowed adversarial pairs: {false_positives}"


def test_factory_toggle_switches_between_all_backends():
    settings = _StubCacheSettings()

    assert build_verifier(settings, backend_override=VerifierBackend.NONE) is None

    v_lex = build_verifier(settings, backend_override="lexical")
    assert isinstance(v_lex, LexicalVerifier)
    assert not v_lex.supports_near_miss_promotion

    v_ce = build_verifier(settings, backend_override="cross_encoder", scorer=lambda a, b: 0.9)
    assert isinstance(v_ce, HybridVerifier)
    assert v_ce.name == "hybrid(lexical+cross_encoder)"
    assert v_ce.supports_near_miss_promotion

    v_onnx = build_verifier(settings, backend_override="onnx", scorer=lambda a, b: 0.9)
    assert isinstance(v_onnx, HybridVerifier)
    assert v_onnx.name == "hybrid(lexical+onnx)"
    assert v_onnx.supports_near_miss_promotion

    asyncio.run(v_ce.aclose())
    asyncio.run(v_onnx.aclose())


@pytest.mark.parametrize("backend", ["cross_encoder", "onnx"])
def test_hybrid_l1_blocks_hard_constraints_before_calling_l2(backend: str):
    l2_called = False

    def spy_scorer(_a: str, _b: str) -> float:
        nonlocal l2_called
        l2_called = True
        return 0.99  # would falsely allow if L1 didn't short-circuit!

    v = build_verifier(_StubCacheSettings(), backend_override=backend, scorer=spy_scorer)
    assert v is not None

    async def _run():
        try:
            res = await v.verify("What changed in Python 3.11?", "What changed in Python 3.12?")
            assert not res.allowed
            assert res.reason and "numeric_mismatch" in res.reason
            assert not l2_called
        finally:
            await v.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "cls,expected_tag",
    [
        (CrossEncoderVerifier, "cross_encoder_reject"),
        (OnnxCrossEncoderVerifier, "onnx_reject"),
    ],
)
def test_neural_verifiers_threshold_and_synonym_promotion(cls, expected_tag: str):
    def fake_scorer(a: str, b: str) -> float:
        if "doubly" in b and "doubly" not in a:
            return 0.12
        return 0.91

    v = cls(threshold=0.75, threads=1, scorer=fake_scorer)

    async def _run():
        try:
            # Blocks single-adjective flip
            r_bad = await v.verify(
                "Write a Python function that reverses a linked list.",
                "Write a Python function that reverses a doubly linked list.",
            )
            assert not r_bad.allowed
            assert r_bad.reason and expected_tag in r_bad.reason
            assert r_bad.score == 0.12

            # Allows synonym paraphrase that strict lexical would reject
            r_good = await v.verify(
                "What is the capital of France?",
                "What's the capital city of France?",
            )
            assert r_good.allowed
            assert r_good.score == 0.91
        finally:
            await v.aclose()

    asyncio.run(_run())
