"""L1 deterministic lexical & constraint verifier (ADR-0007).

Pure Python, ~1ms, zero ML dependencies:
1. Negation markers (never placed in stopwords) must match symmetrically.
2. Numeric / year / version tokens must match symmetrically.
3. Rare content words (outside conversational stopwords and high-frequency
   corpus words from evals/golden_set.jsonl) must match symmetrically.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from llm_gateway.cache.verifiers.base import VerificationResult

LexicalMode = Literal["constraints_only", "rare_word_and_constraints", "full_containment"]

# Negation / exclusion markers — NEVER placed in stopwords.
NEGATION_TOKENS: frozenset[str] = frozenset(
    {
        "not",
        "no",
        "never",
        "without",
        "avoid",
        "avoiding",
        "except",
        "excluding",
        "exclude",
        "non",
        "dont",
        "doesnt",
        "didnt",
        "cant",
        "cannot",
        "wont",
        "wouldnt",
        "shouldnt",
        "isnt",
        "arent",
        "wasnt",
        "werent",
        "neither",
        "nor",
        "none",
        "instead",
    }
)

# High-frequency English conversational framing words. Negations are strictly excluded.
CONVERSATIONAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "being",
        "brief",
        "briefly",
        "by",
        "can",
        "could",
        "create",
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
        "from",
        "get",
        "give",
        "has",
        "have",
        "help",
        "hey",
        "hi",
        "how",
        "i",
        "im",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "know",
        "let",
        "like",
        "make",
        "me",
        "my",
        "of",
        "on",
        "or",
        "please",
        "provide",
        "quick",
        "quickly",
        "say",
        "should",
        "show",
        "simple",
        "simply",
        "so",
        "some",
        "summarize",
        "summary",
        "tell",
        "that",
        "the",
        "their",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "understand",
        "us",
        "use",
        "using",
        "want",
        "was",
        "we",
        "were",
        "what",
        "whats",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "work",
        "working",
        "works",
        "would",
        "write",
        "you",
        "your",
    }
)

_APOSTROPHE = re.compile(r"['\u2019]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:[._-][a-z0-9]+)*")
_NUMERIC_RE = re.compile(r"\b(?:v?\d+(?:\.\d+)*%?)\b")


def _tokenize(text: str) -> list[str]:
    cleaned = _APOSTROPHE.sub("", text.lower())
    return _WORD_RE.findall(cleaned)


def _extract_negations(tokens: list[str]) -> frozenset[str]:
    return frozenset(t for t in tokens if t in NEGATION_TOKENS)


def _extract_numerics(text: str) -> frozenset[str]:
    return frozenset(_NUMERIC_RE.findall(text.lower()))


def load_common_words(
    corpus_path: Path | None,
    *,
    min_doc_freq: float = 0.02,
) -> frozenset[str]:
    """Compute common corpus words from golden_set.jsonl (ADR-0007)."""
    if corpus_path is None or not corpus_path.exists():
        return frozenset()

    doc_counts: Counter[str] = Counter()
    total_docs = 0
    for line in corpus_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            prompt = json.loads(line).get("prompt", "")
        except json.JSONDecodeError:
            continue
        if not isinstance(prompt, str) or not prompt:
            continue
        total_docs += 1
        doc_counts.update(set(_tokenize(prompt)))

    if total_docs == 0:
        return frozenset()

    cutoff = total_docs * min_doc_freq
    return frozenset(
        word
        for word, count in doc_counts.items()
        if count >= cutoff and word not in NEGATION_TOKENS
    )


class LexicalVerifier:
    """Deterministic L1 cache-hit guard (ADR-0007)."""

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
        self.mode = mode
        corpus_common = (
            common_words
            if common_words is not None
            else load_common_words(corpus_path, min_doc_freq=min_doc_freq)
        )
        self._common_words: frozenset[str] = (
            CONVERSATIONAL_STOPWORDS | corpus_common
        ) - NEGATION_TOKENS

    def verify_sync(self, stored_prompt: str, query_prompt: str) -> VerificationResult:
        """Synchronous verification helper for pure unit tests and offline evals."""
        if not stored_prompt or not query_prompt:
            # Fail-open for legacy SQLite rows written before prompt_text existed (ADR-0007).
            return VerificationResult(allowed=True, backend=self.name)

        stored_tokens = _tokenize(stored_prompt)
        query_tokens = _tokenize(query_prompt)

        # 1. Negation constraint check
        stored_neg = _extract_negations(stored_tokens)
        query_neg = _extract_negations(query_tokens)
        if stored_neg != query_neg:
            diff = sorted(stored_neg ^ query_neg)
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: negation_mismatch({','.join(diff)})",
                backend=self.name,
            )

        # 2. Numeric / year / version constraint check
        stored_nums = _extract_numerics(stored_prompt)
        query_nums = _extract_numerics(query_prompt)
        if stored_nums != query_nums:
            diff = sorted(stored_nums ^ query_nums)
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: numeric_mismatch({','.join(diff)})",
                backend=self.name,
            )

        if self.mode == "constraints_only":
            return VerificationResult(allowed=True, backend=self.name)

        # 3. Lexical containment check
        ignored = (
            CONVERSATIONAL_STOPWORDS
            if self.mode == "full_containment"
            else self._common_words
        )
        stored_content = {
            t for t in stored_tokens if t not in ignored and not _NUMERIC_RE.fullmatch(t)
        }
        query_content = {
            t for t in query_tokens if t not in ignored and not _NUMERIC_RE.fullmatch(t)
        }

        diff_tokens = sorted(stored_content ^ query_content)
        if diff_tokens:
            label = "content_mismatch" if self.mode == "full_containment" else "rare_word_mismatch"
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: {label}({','.join(diff_tokens[:6])})",
                backend=self.name,
            )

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
