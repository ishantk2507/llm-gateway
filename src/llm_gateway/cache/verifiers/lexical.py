"""L1 deterministic lexical, constraint, directional & Unicode verifier (ADR-0007).

Orchestrates six fast (~0.1 ms), zero-ML-dependency safety checks over rules
from ``lexical_rules.py`` and extractors from ``lexical_extract.py``:

1. Input hygiene (fail-closed on empty/whitespace queries; fail-open on exact
   ``""`` legacy SQLite rows).
2. Negation multiplicity (`not`, `never`, `without`, `non-`, `no-`).
3. Polarity & temporal antonyms (`enable`/`disable`, `before`/`after`, `asc`/`desc`).
4. Ordered numeric, decimal, percentage, sign, unit & version tokens.
5. Math, comparison, currency, code syntax & Big-O operators.
6. Directional & contrastive operand-order relations (`USD to INR`, `X but not Y`).
7. Unicode-aware lexical containment (skipped in ``constraints_only`` mode).
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from llm_gateway.cache.verifiers.base import VerificationResult
from llm_gateway.cache.verifiers.lexical_extract import (
    extract_directional_relations,
    extract_negations,
    extract_numerics,
    extract_operators,
    extract_polarity,
    filter_content_tokens,
    load_common_words,
    normalize_text,
    tokenize,
)
from llm_gateway.cache.verifiers.lexical_rules import (
    CONVERSATIONAL_STOPWORDS,
    NEGATION_TOKENS,
    VALID_LEXICAL_MODES,
)

LexicalMode = Literal["constraints_only", "rare_word_and_constraints", "full_containment"]


class LexicalVerifier:
    """Deterministic L1 semantic-cache equivalence guard (ADR-0007)."""

    name: str = "lexical"
    supports_near_miss_promotion: bool = False

    def __init__(
        self,
        *,
        mode: LexicalMode = "rare_word_and_constraints",
        common_words: frozenset[str] | None = None,
        corpus_path: Path | None = None,
        min_doc_freq: float = 0.02,
    ) -> None:
        if mode not in VALID_LEXICAL_MODES:
            allowed = sorted(VALID_LEXICAL_MODES)
            raise ValueError(f"unknown lexical verifier mode {mode!r}; expected one of {allowed}")
        self.mode = mode
        corpus_common = (
            common_words
            if common_words is not None
            else load_common_words(corpus_path, min_doc_freq=min_doc_freq)
        )
        self._common_words: frozenset[str] = (
            CONVERSATIONAL_STOPWORDS | corpus_common
        ) - NEGATION_TOKENS

    def _reject(self, detail: str) -> VerificationResult:
        return VerificationResult(allowed=False, reason=f"guard_block: {detail}", backend=self.name)

    def verify_sync(self, stored_prompt: str, query_prompt: str) -> VerificationResult:
        """Run all L1 equivalence checks synchronously."""
        if not query_prompt or not query_prompt.strip():
            return self._reject("empty_query")
        if stored_prompt == "":
            # Fail open ONLY on legacy pre-migration SQLite rows (ADR-0007).
            return VerificationResult(allowed=True, backend=self.name)
        if not stored_prompt.strip():
            return self._reject("empty_stored_prompt")

        stored_norm = normalize_text(stored_prompt)
        query_norm = normalize_text(query_prompt)
        stored_tokens = tokenize(stored_norm)
        query_tokens = tokenize(query_norm)

        # 1. Negation multiplicity
        stored_neg, query_neg = extract_negations(stored_tokens), extract_negations(query_tokens)
        if stored_neg != query_neg:
            diff = sorted((stored_neg - query_neg).keys() | (query_neg - stored_neg).keys())
            return self._reject(f"negation_mismatch({','.join(diff)})")

        # 2. Polarity & temporal antonyms
        stored_pol, query_pol = extract_polarity(stored_tokens), extract_polarity(query_tokens)
        if stored_pol != query_pol:
            diff = sorted((stored_pol - query_pol).keys() | (query_pol - stored_pol).keys())
            return self._reject(f"polarity_mismatch({','.join(diff)})")

        # 3. Ordered numerics, decimals, units, versions & signs
        stored_nums, query_nums = extract_numerics(stored_norm), extract_numerics(query_norm)
        if stored_nums != query_nums:
            return self._reject(f"numeric_mismatch({stored_nums}!={query_nums})")

        # 4. Symbolic operators, currency & Big-O syntax
        stored_ops, query_ops = extract_operators(stored_norm), extract_operators(query_norm)
        if stored_ops != query_ops:
            diff = sorted((stored_ops - query_ops).keys() | (query_ops - stored_ops).keys())
            return self._reject(f"operator_mismatch({','.join(diff[:6])})")

        # 5. Directional & contrastive operand-order relations
        stored_rels = extract_directional_relations(stored_norm)
        query_rels = extract_directional_relations(query_norm)
        if stored_rels != query_rels:
            return self._reject(f"directional_mismatch({stored_rels}!={query_rels})")

        if self.mode == "constraints_only":
            return VerificationResult(allowed=True, backend=self.name)

        # 6. Unicode-aware lexical containment
        ignored = (
            CONVERSATIONAL_STOPWORDS if self.mode == "full_containment" else self._common_words
        )
        stored_content = filter_content_tokens(stored_tokens, ignored)
        query_content = filter_content_tokens(query_tokens, ignored)
        diff_tokens = sorted(stored_content ^ query_content)
        if diff_tokens:
            label = "content_mismatch" if self.mode == "full_containment" else "rare_word_mismatch"
            return self._reject(f"{label}({','.join(diff_tokens[:6])})")

        return VerificationResult(allowed=True, backend=self.name)

    async def verify(
        self,
        stored_prompt: str,
        query_prompt: str,
        *,
        similarity: float | None = None,
    ) -> VerificationResult:
        return self.verify_sync(stored_prompt, query_prompt)

    async def aclose(self) -> None:
        pass


__all__ = ["LexicalMode", "LexicalVerifier", "load_common_words"]
