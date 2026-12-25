"""Pure text normalization and constraint extractors for the L1 lexical verifier.

Every function in this module is stateless and side-effect-free, making each
constraint dimension easy to read and unit-test in isolation.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path

from llm_gateway.cache.verifiers.lexical_rules import (
    APOSTROPHE_RE,
    BIG_O_RE,
    BINARY_OP_WORD_RE,
    BUT_NOT_RE,
    CONTRACTIONS,
    CONVERT_TO_RE,
    FROM_TO_RE,
    INFINITIVE_VERBS,
    LEADING_DOT_RE,
    NEGATION_TOKENS,
    NUMERIC_TOKEN_RE,
    OPERATOR_RE,
    POLARITY_TOKENS,
    SAFE_CORPUS_FRAMING,
    THOUSANDS_RE,
    WORD_RE,
)


def normalize_text(text: str) -> str:
    """Lowercase, expand standard contractions, and normalize number formatting."""
    s = text.lower().strip()
    for pat, repl in CONTRACTIONS:
        s = pat.sub(repl, s)
    s = THOUSANDS_RE.sub("", s)
    s = LEADING_DOT_RE.sub(r"0.\1", s)
    return s


def tokenize(normalized: str) -> list[str]:
    """Unicode-aware tokenization preserving CJK characters and splitting hyphens."""
    return WORD_RE.findall(APOSTROPHE_RE.sub("", normalized))


def extract_negations(tokens: list[str]) -> Counter[str]:
    """Count negation markers so double negations never collapse into single ones."""
    return Counter(t for t in tokens if t in NEGATION_TOKENS)


def extract_polarity(tokens: list[str]) -> Counter[str]:
    """Count polarity/temporal markers (enable/disable, before/after, asc/desc)."""
    return Counter(t for t in tokens if t in POLARITY_TOKENS)


def extract_numerics(normalized: str) -> list[str]:
    """Extract ordered numeric, version, unit, scientific, and signed tokens."""
    found: list[str] = []
    for match in NUMERIC_TOKEN_RE.finditer(normalized):
        sign = match.group("sign") or ""
        prefix = (match.group("prefix") or "").lower()
        num = match.group("num").lower()
        unit = (match.group("unit") or "").lower()
        if sign and prefix:
            sign = ""  # avoid treating hyphenated word prefixes as negative signs
        found.append(f"{sign}{prefix}{num}{unit}")
    return found


def extract_operators(normalized: str) -> Counter[str]:
    """Extract math, comparison, currency, code operators, and Big-O expressions."""
    ops = Counter(OPERATOR_RE.findall(normalized))
    for match in BIG_O_RE.finditer(normalized):
        expr = re.sub(r"\s+", " ", match.group(0)).strip()
        ops[expr] += 1
    return ops


def extract_directional_relations(normalized: str) -> list[tuple[str, str, str]]:
    """Extract ordered source->target and contrastive relations (e.g. USD to INR)."""
    rels: list[tuple[str, str, str]] = []
    for m in FROM_TO_RE.finditer(normalized):
        rels.append(("from_to", m.group(1), m.group(2)))
    for m in CONVERT_TO_RE.finditer(normalized):
        rels.append(("to", m.group(1), m.group(2)))
    for m in BINARY_OP_WORD_RE.finditer(normalized):
        op = re.sub(r"\s+", "_", m.group(2))
        rels.append((op, m.group(1), m.group(3)))
    for m in BUT_NOT_RE.finditer(normalized):
        rels.append(("but_not", m.group(1), m.group(2)))
    return sorted(rels)


def filter_content_tokens(tokens: list[str], ignored: frozenset[str]) -> set[str]:
    """Return meaningful content tokens after excluding safe framing words."""
    content: set[str] = set()
    for idx, tok in enumerate(tokens):
        if tok in ignored:
            continue
        # Ignore "to" only when it introduces an infinitive verb ("how to make").
        if tok == "to" and idx + 1 < len(tokens) and tokens[idx + 1] in INFINITIVE_VERBS:
            continue
        if NUMERIC_TOKEN_RE.fullmatch(tok):
            continue
        content.add(tok)
    return content


def load_common_words(
    corpus_path: Path | None,
    *,
    min_doc_freq: float = 0.02,
) -> frozenset[str]:
    """Compute safe high-frequency framing words from golden_set.jsonl (ADR-0007).

    Restricted to ``SAFE_CORPUS_FRAMING`` so domain-specific corpora can never
    strip core technical nouns (``python``, ``database``, ``cache``, ``latency``).
    """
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
        doc_counts.update(set(tokenize(normalize_text(prompt))))

    if total_docs == 0:
        return frozenset()

    cutoff = total_docs * min_doc_freq
    return frozenset(
        word
        for word, count in doc_counts.items()
        if count >= cutoff and word in SAFE_CORPUS_FRAMING and word not in NEGATION_TOKENS
    )
