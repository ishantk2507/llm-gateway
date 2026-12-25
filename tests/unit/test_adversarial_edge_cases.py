"""Adversarial QA / red-team edge cases exposing real blind spots in semantic-cache verifiers.

Every test in this module asserts the *expected safe behavior* for a concrete
edge case and is expected to FAIL against the current implementation until the
underlying defect is fixed.

Run with:
    PYTHONPATH=src /opt/pipx/bin/pytest -v --noconftest tests/unit/test_adversarial_edge_cases.py
"""

from __future__ import annotations

import asyncio
import math
from dataclasses import dataclass
from pathlib import Path

import pytest

from llm_gateway.cache.verifiers import (
    CrossEncoderVerifier,
    HybridVerifier,
    LexicalVerifier,
    OnnxCrossEncoderVerifier,
    build_verifier,
)
from llm_gateway.cache.verifiers.cross_encoder import _to_probability
from llm_gateway.cache.verifiers.onnx import _softmax_positive

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "evals" / "golden_set.jsonl"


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
def lexical_verifier() -> LexicalVerifier:
    return LexicalVerifier(mode="rare_word_and_constraints", corpus_path=CORPUS_PATH)


# ---------------------------------------------------------------------------
# 1. Directional & Word-Order Flips (Bag-of-Words Blind Spot)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Convert USD to INR", "Convert INR to USD"),
        ("Migrate from PostgreSQL to MySQL", "Migrate from MySQL to PostgreSQL"),
        ("Translate English to Japanese", "Translate Japanese to English"),
    ],
)
def test_blocks_directional_swaps_with_identical_tokens(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """Bag-of-words set comparison cannot detect source/target reversals."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Directional swap falsely allowed: {stored!r} vs {query!r}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Compute A minus B", "Compute B minus A"),
        ("Calculate 10 divided by 2", "Calculate 2 divided by 10"),
        ("List 2 pros and 5 cons", "List 5 pros and 2 cons"),
    ],
)
def test_blocks_asymmetric_operand_and_number_order_flips(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """Both tokens and extracted numbers are compared as unordered sets."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Asymmetric order flip falsely allowed: {stored!r} vs {query!r}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Allow admin but not guest", "Allow guest but not admin"),
        (
            "Do not cache responses that do not expire",
            "Do cache responses that do not expire",
        ),
    ],
)
def test_blocks_negation_scope_and_double_negation_flips(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """Unordered negation sets miss scope attachment and collapse double negation."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Negation scope/multiplicity flip falsely allowed: {stored!r} vs {query!r}"


# ---------------------------------------------------------------------------
# 2. High-Frequency Corpus Stopword Poisoning & Over-Broad Stopwords
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored,query",
    [
        ("How do I optimize a database?", "How do I optimize a cache?"),
        ("How do I reduce LLM latency?", "How do I reduce LLM cost?"),
        ("Write a function to reverse a list", "Write a Python function to reverse a list"),
        ("Give me three reasons for outage", "Give me reasons for outage"),
    ],
)
def test_corpus_common_words_do_not_ignore_core_domain_entities(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """load_common_words(min_doc_freq=0.02) strips domain nouns like database/cache/latency/cost/python/three."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, (
        f"Domain entity/quantifier swap masked by corpus common words: {stored!r} vs {query!r}"
    )


def test_unrelated_prompts_of_corpus_common_words_do_not_collide(
    lexical_verifier: LexicalVerifier,
) -> None:
    """Completely unrelated prompts reduce to empty content sets when all tokens exceed 2% corpus DF."""
    stored = "Compare latency and cost"
    query = "Design a distributed Python API gateway"
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Unrelated prompts collided with empty rare-word sets: {stored!r} vs {query!r}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Who invented Kubernetes?", "When was Kubernetes invented?"),
        ("Filter rows matching alpha and beta", "Filter rows matching alpha or beta"),
        ("Export JSON to Redis", "Export JSON from Redis"),
    ],
)
def test_conversational_stopwords_do_not_mask_interrogative_boolean_or_direction_flips(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """CONVERSATIONAL_STOPWORDS strips who/when, and/or, and to/from, masking semantic flips."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Stopword-masked semantic flip falsely allowed: {stored!r} vs {query!r}"


# ---------------------------------------------------------------------------
# 3. Stripped Operators, Negative Signs, Currency Symbols & Code Syntax
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Check if x > 5", "Check if x < 5"),
        ("Check if x == 5", "Check if x != 5"),
        ("Evaluate a + b", "Evaluate a - b"),
        ("What does x++ do?", "What does x-- do?"),
    ],
)
def test_blocks_comparison_and_arithmetic_operator_flips(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """_WORD_RE strips all math/code operators (<, >, ==, !=, +, -, ++, --)."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Operator flip falsely allowed: {stored!r} vs {query!r}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Convert -40 Celsius to Fahrenheit", "Convert 40 Celsius to Fahrenheit"),
        ("Convert $100 to yen", "Convert €100 to yen"),
    ],
)
def test_blocks_negative_sign_and_currency_symbol_flips(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """Leading minus signs and currency symbols ($, €) are stripped by both _WORD_RE and _NUMERIC_RE."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Sign/currency flip falsely allowed: {stored!r} vs {query!r}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Write a quicksort in C", "Write a quicksort in C++"),
        ("Compare O(n) and O(log n)", "Compare O(n log n)"),
    ],
)
def test_blocks_symbol_distinguished_languages_and_complexity(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """C vs C++ and O(n) + O(log n) vs O(n log n) collapse after stripping punctuation and stopwords."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Syntax-distinguished technical prompt falsely allowed: {stored!r} vs {query!r}"


# ---------------------------------------------------------------------------
# 4. Numeric Formatting, Regex Boundary Bugs & Attached Units
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Set threshold to .5", "Set threshold to 5"),
        ("Give a 10% discount", "Give a 10 discount"),
    ],
)
def test_blocks_leading_dot_decimal_and_percent_boundary_bugs(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """'.5' extracts as '5' (10x error) and '%?' before '\\b' backtracks so '10%' extracts as '10'."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Numeric magnitude/unit flip falsely allowed: {stored!r} vs {query!r}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Set timeout to 10ms", "Set timeout to 100ms"),
        ("Allocate 10GB of RAM", "Allocate 10MB of RAM"),
        ("Use sha256 hashing", "Use sha512 hashing"),
        ("Configure ipv4 routing", "Configure ipv6 routing"),
        ("What changed in Python3.11?", "What changed in Python2.11?"),
        ("Allocate 1e6 rows", "Allocate 1e9 rows"),
    ],
)
def test_hybrid_l1_blocks_attached_unit_and_alphanumeric_numeric_flips_before_l2(
    stored: str, query: str
) -> None:
    """_NUMERIC_RE uses \\b on both sides, so L1 constraints_only misses attached units & version suffixes."""
    l2_called = False

    def permissive_l2(_a: str, _b: str) -> float:
        nonlocal l2_called
        l2_called = True
        return 0.99

    verifier = build_verifier(_StubCacheSettings(), backend_override="onnx", scorer=permissive_l2)
    assert isinstance(verifier, HybridVerifier)

    async def _run() -> None:
        try:
            res = await verifier.verify(stored, query)
            assert not res.allowed and not l2_called, (
                f"Hybrid L1 failed to short-circuit numeric/unit flip ({stored!r} vs {query!r}); "
                f"l2_called={l2_called}, res={res}"
            )
        finally:
            await verifier.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Format 1000 items", "Format 1,000 items"),
        ("Set threshold to 0.5", "Set threshold to .5"),
    ],
)
def test_allows_equivalent_numeric_formatting_paraphrases(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """Equivalent numeric representations ('1000' vs '1,000', '0.5' vs '.5') are falsely rejected."""
    res = lexical_verifier.verify_sync(stored, query)
    assert res.allowed, f"Equivalent numeric formatting falsely blocked: {res.reason}"


# ---------------------------------------------------------------------------
# 5. Negation Contractions, Hyphenated Negations & Antonym / Polarity Flips
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Don't use recursion in Python", "Do not use recursion in Python"),
        ("I can't connect to Postgres", "I cannot connect to Postgres"),
        ("Why isn't Redis responding?", "Why is Redis not responding?"),
    ],
)
def test_allows_equivalent_negation_contraction_expansions(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """Exact negation token set equality rejects standard contractions ('dont' != 'not', 'cant' != 'cannot')."""
    res = lexical_verifier.verify_sync(stored, query)
    assert res.allowed, f"Equivalent negation contraction falsely blocked: {res.reason}"


@pytest.mark.parametrize(
    "stored,query",
    [
        ("Write a blocking socket server", "Write a non-blocking socket server"),
        ("Send a cache header", "Send a no-cache header"),
        ("Why has the pod started?", "Why hasn't the pod started?"),
        ("Enable caching in nginx", "Disable caching in nginx"),
        ("Run migration before deployment", "Run migration after deployment"),
        ("Sort results ascending", "Sort results descending"),
    ],
)
def test_hybrid_l1_blocks_hyphenated_negations_missing_contractions_and_polarity_flips(
    stored: str, query: str
) -> None:
    """Hybrid L1 (constraints_only) fails to block hyphenated 'non-'/'no-', 'hasnt', and polarity/temporal flips."""
    l2_called = False

    def permissive_l2(_a: str, _b: str) -> float:
        nonlocal l2_called
        l2_called = True
        return 0.99

    verifier = build_verifier(
        _StubCacheSettings(), backend_override="cross_encoder", scorer=permissive_l2
    )
    assert isinstance(verifier, HybridVerifier)

    async def _run() -> None:
        try:
            res = await verifier.verify(stored, query)
            assert not res.allowed and not l2_called, (
                f"Hybrid L1 missed polarity/negation flip ({stored!r} vs {query!r}); "
                f"l2_called={l2_called}, res={res}"
            )
        finally:
            await verifier.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 6. Unicode / Non-Latin Scripts & Empty / Whitespace Prompts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "stored,query",
    [
        ("如何反转单链表？", "如何反转双向链表？"),
        ("भारत की राजधानी क्या है?", "जापान की राजधानी क्या है?"),
        ("Как удалить файл в Linux?", "Как создать файл в Linux?"),
    ],
)
def test_blocks_non_latin_script_semantic_flips(
    lexical_verifier: LexicalVerifier, stored: str, query: str
) -> None:
    """_WORD_RE only matches ASCII [a-z0-9], dropping all non-Latin text and allowing unrelated prompts."""
    res = lexical_verifier.verify_sync(stored, query)
    assert not res.allowed, f"Non-Latin semantic flip falsely allowed: {stored!r} vs {query!r}"


def test_blocks_empty_query_prompt_instead_of_failing_open(
    lexical_verifier: LexicalVerifier,
) -> None:
    """Fail-open was intended for empty legacy stored_prompt, NOT empty query_prompt matching any cached entry."""
    res = lexical_verifier.verify_sync(
        "Write a Python function that reverses a doubly linked list.", ""
    )
    assert not res.allowed, "Empty query_prompt should never fail-open against a populated stored_prompt"


def test_whitespace_only_stored_prompt_does_not_match_common_word_query(
    lexical_verifier: LexicalVerifier,
) -> None:
    """Whitespace-only stored_prompt bypasses empty check and collides with all-common-word queries."""
    res = lexical_verifier.verify_sync("   ", "Compare latency and cost")
    assert not res.allowed, "Whitespace-only stored prompt falsely matched a real query"


@pytest.mark.parametrize("cls", [CrossEncoderVerifier, OnnxCrossEncoderVerifier])
def test_neural_verifiers_handle_whitespace_only_prompt_without_invoking_scorer(
    cls: type[CrossEncoderVerifier] | type[OnnxCrossEncoderVerifier],
) -> None:
    """'   ' bypasses `if not stored_prompt:` and invokes the neural scorer inconsistently with ''."""
    called = False

    def spy_scorer(_a: str, _b: str) -> float:
        nonlocal called
        called = True
        return 0.1

    v = cls(threshold=0.75, threads=1, scorer=spy_scorer)

    async def _run() -> None:
        try:
            await v.verify("   ", "Explain circuit breakers")
            assert not called, f"{cls.__name__} invoked scorer on whitespace-only stored_prompt"
        finally:
            await v.aclose()

    asyncio.run(_run())


# ---------------------------------------------------------------------------
# 7. Neural Verifier Math, Runtime Crashes & Config Validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls", [CrossEncoderVerifier, OnnxCrossEncoderVerifier])
def test_neural_verifiers_handle_extreme_negative_logits_without_overflow(
    cls: type[CrossEncoderVerifier] | type[OnnxCrossEncoderVerifier],
) -> None:
    """Raw logit -1000.0 causes math.exp(1000.0) OverflowError instead of probability ~0.0 rejection."""
    v = cls(threshold=0.75, threads=1, scorer=lambda _a, _b: -1000.0)

    async def _run() -> None:
        try:
            res = await v.verify("Reverse a linked list", "Reverse a doubly linked list")
            assert not res.allowed
            assert res.score == 0.0
        finally:
            await v.aclose()

    asyncio.run(_run())


def test_onnx_softmax_positive_handles_extreme_negative_single_logit() -> None:
    """_softmax_positive([-1000.0]) raises OverflowError on single-logit ONNX outputs."""
    prob = _softmax_positive([-1000.0])
    assert prob == 0.0


@pytest.mark.parametrize("logits", [[800.0, 790.0], [-800.0, -790.0]])
def test_cross_encoder_two_class_softmax_is_numerically_stable(logits: list[float]) -> None:
    """CrossEncoderVerifier._score_sync lacks max-shift softmax, causing OverflowError or ZeroDivisionError."""

    class _FakeModel:
        def predict(self, _pairs: list[tuple[str, str]]) -> list[list[float]]:
            return [logits]

    v = CrossEncoderVerifier(threshold=0.75, threads=1)
    v._model = _FakeModel()
    try:
        prob = v._score_sync("prompt a", "prompt b")
        assert 0.0 <= prob <= 1.0
    finally:
        asyncio.run(v.aclose())


def test_to_probability_is_monotonic_across_zero_and_one_boundaries() -> None:
    """Heuristic `if 0 <= x <= 1: return x else sigmoid(x)` is non-monotonic (1.05 < 0.9; -0.01 > 0.1)."""
    assert _to_probability(1.05) >= _to_probability(0.9), (
        f"Non-monotonicity: score 1.05 ({_to_probability(1.05):.4f}) < score 0.9 ({_to_probability(0.9):.4f})"
    )
    assert _to_probability(0.1) >= _to_probability(-0.01), (
        f"Non-monotonicity: score 0.1 ({_to_probability(0.1):.4f}) < score -0.01 ({_to_probability(-0.01):.4f})"
    )


@pytest.mark.parametrize("cls", [CrossEncoderVerifier, OnnxCrossEncoderVerifier])
def test_neural_verifiers_do_not_allow_positive_infinity_score(
    cls: type[CrossEncoderVerifier] | type[OnnxCrossEncoderVerifier],
) -> None:
    """+inf scorer corruption silently yields allowed=True (score=1.0)."""

    async def _run() -> None:
        v_inf = cls(threshold=0.75, threads=1, scorer=lambda _a, _b: float("inf"))
        try:
            res_inf = await v_inf.verify("prompt a", "prompt b")
            assert not res_inf.allowed, f"{cls.__name__} allowed cache hit on corrupted +inf score"
        finally:
            await v_inf.aclose()

    asyncio.run(_run())


@pytest.mark.parametrize("cls", [CrossEncoderVerifier, OnnxCrossEncoderVerifier])
def test_neural_verifiers_do_not_leak_nan_score(
    cls: type[CrossEncoderVerifier] | type[OnnxCrossEncoderVerifier],
) -> None:
    """NaN scorer output leaks non-finite score=nan into VerificationResult."""

    async def _run() -> None:
        v_nan = cls(threshold=0.75, threads=1, scorer=lambda _a, _b: float("nan"))
        try:
            res_nan = await v_nan.verify("prompt a", "prompt b")
            assert res_nan.score is None or math.isfinite(res_nan.score), (
                f"{cls.__name__} leaked non-finite NaN score in VerificationResult: {res_nan}"
            )
        finally:
            await v_nan.aclose()

    asyncio.run(_run())


def test_lexical_verifier_and_factory_reject_unknown_mode() -> None:
    """Typos like 'constraint_only' silently fall through to rare_word_and_constraints instead of raising ValueError."""
    with pytest.raises(ValueError):
        LexicalVerifier(mode="constraint_only")  # type: ignore[arg-type]

    settings = _StubCacheSettings(verifier_mode="constraint_only")
    with pytest.raises(ValueError):
        build_verifier(settings, backend_override="lexical")
