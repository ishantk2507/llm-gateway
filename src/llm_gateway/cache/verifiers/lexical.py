"""L1 deterministic lexical, constraint, directional & Unicode verifier (ADR-0007).

Pure Python, ~0.05ms, zero ML dependencies:
1. Input hygiene: rejects empty/whitespace queries and whitespace-only stored
   prompts; fails open ONLY on exact ``""`` legacy rows (ADR-0007).
2. Contraction expansion: normalizes standard English contractions
   (``don't`` -> ``do not``, ``can't`` -> ``can not``, ``isn't`` -> ``is not``)
   so equivalent paraphrases match while catching ``hasn't``/``haven't``/``hadn't``.
3. Constraint tokens:
   - Negation multiplicity & contrastive scope (``X but not Y``)
   - Polarity & temporal antonyms (``enable``/``disable``, ``before``/``after``,
     ``ascending``/``descending``, ``non-``/``no-`` hyphenated prefixes)
   - Ordered numeric, decimal, percentage, sign, attached-unit & alphanumeric
     version tokens (``0.5`` == ``.5`` != ``5``, ``1,000`` == ``1000``,
     ``10%`` != ``10``, ``-40`` != ``40``, ``10ms`` != ``100ms``,
     ``sha256`` != ``sha512``, ``Python3.11`` != ``Python2.11``, ``1e6`` != ``1e9``)
   - Math, comparison, currency & code syntax operators (``>`` vs ``<``,
     ``==`` vs ``!=``, ``+`` vs ``-``, ``++`` vs ``--``, ``$`` vs ``€``, ``C`` vs ``C++``)
4. Directional & operand-order relations (``USD to INR`` vs ``INR to USD``,
   ``from Postgres to MySQL``, ``A minus B``, ``allow admin but not guest``).
5. Unicode-aware lexical containment (handles CJK, Devanagari, Cyrillic, Latin)
   without corpus stopword poisoning on technical domain nouns.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Literal

from llm_gateway.cache.verifiers.base import VerificationResult

LexicalMode = Literal["constraints_only", "rare_word_and_constraints", "full_containment"]
VALID_LEXICAL_MODES: frozenset[str] = frozenset(
    {"constraints_only", "rare_word_and_constraints", "full_containment"}
)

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
        "neither",
        "nor",
        "none",
        "instead",
    }
)

# High-signal polarity & temporal constraint words checked even in constraints_only.
POLARITY_TOKENS: frozenset[str] = frozenset(
    {
        "enable",
        "enabled",
        "enabling",
        "disable",
        "disabled",
        "disabling",
        "before",
        "after",
        "ascending",
        "descending",
        "asc",
        "desc",
        "include",
        "including",
        "allow",
        "deny",
        "true",
        "false",
        "min",
        "max",
        "shallow",
        "deep",
        "synchronous",
        "asynchronous",
        "sync",
        "async",
        "left",
        "right",
        "inner",
        "outer",
    }
)

# Safe English conversational framing words ONLY.
# Strictly excludes negations, interrogatives (who/when/where/why),
# boolean connectives (and/or), and directional prepositions (from/into).
CONVERSATIONAL_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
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
        "describe",
        "did",
        "do",
        "does",
        "explain",
        "for",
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
        "understand",
        "us",
        "use",
        "using",
        "want",
        "was",
        "we",
        "were",
        "what",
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

# Corpus-learned common words are restricted to safe English glue/framing words
# so a tech-heavy golden_set.jsonl can never strip domain nouns like
# "python", "database", "cache", "latency", "cost", "api", or "three".
_SAFE_CORPUS_FRAMING: frozenset[str] = CONVERSATIONAL_STOPWORDS | frozenset(
    {"answer", "detail", "details", "example", "examples", "question", "short"}
)

# Standard English contraction expansions (applied before tokenization).
_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcan['\u2019]t\b"), "can not"),
    (re.compile(r"\bcannot\b"), "can not"),
    (re.compile(r"\bwon['\u2019]t\b"), "will not"),
    (re.compile(r"\bshan['\u2019]t\b"), "shall not"),
    (re.compile(r"\bdon['\u2019]t\b"), "do not"),
    (re.compile(r"\bdoesn['\u2019]t\b"), "does not"),
    (re.compile(r"\bdidn['\u2019]t\b"), "did not"),
    (re.compile(r"\bisn['\u2019]t\b"), "is not"),
    (re.compile(r"\baren['\u2019]t\b"), "are not"),
    (re.compile(r"\bwasn['\u2019]t\b"), "was not"),
    (re.compile(r"\bweren['\u2019]t\b"), "were not"),
    (re.compile(r"\bhasn['\u2019]t\b"), "has not"),
    (re.compile(r"\bhaven['\u2019]t\b"), "have not"),
    (re.compile(r"\bhadn['\u2019]t\b"), "had not"),
    (re.compile(r"\bwouldn['\u2019]t\b"), "would not"),
    (re.compile(r"\bshouldn['\u2019]t\b"), "should not"),
    (re.compile(r"\bcouldn['\u2019]t\b"), "could not"),
    (re.compile(r"\bmustn['\u2019]t\b"), "must not"),
    (re.compile(r"\bwhat['\u2019]s\b"), "what is"),
    (re.compile(r"\bwho['\u2019]s\b"), "who is"),
    (re.compile(r"\bwhere['\u2019]s\b"), "where is"),
    (re.compile(r"\bwhen['\u2019]s\b"), "when is"),
    (re.compile(r"\bwhy['\u2019]s\b"), "why is"),
    (re.compile(r"\bhow['\u2019]s\b"), "how is"),
    (re.compile(r"\bit['\u2019]s\b"), "it is"),
    (re.compile(r"\bthat['\u2019]s\b"), "that is"),
    (re.compile(r"\bthere['\u2019]s\b"), "there is"),
    (re.compile(r"\bi['\u2019]m\b"), "i am"),
)

_THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_LEADING_DOT_RE = re.compile(r"(?<![\w.])\.(\d+)")
_APOSTROPHE = re.compile(r"['\u2019]")

# Unicode word tokenization (keeps CJK chars distinct, splits hyphens so
# "non-blocking" -> ["non", "blocking"] and "no-cache" -> ["no", "cache"]).
_CJK_RANGE = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
_WORD_RE = re.compile(
    rf"[{_CJK_RANGE}]|[^\W_{_CJK_RANGE}]+(?:\.[^\W_{_CJK_RANGE}]+)*",
    re.UNICODE,
)

# Ordered numeric / version / scientific / unit / signed number extractor.
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![a-z0-9_.])"
    r"(?P<sign>-)?"
    r"(?P<prefix>[a-z]+)?"
    r"(?P<num>\d+(?:\.\d+)*(?:e[+-]?\d+)?)"
    r"(?P<unit>%|[a-z]+)?"
    r"(?![a-z0-9_.])",
    re.IGNORECASE,
)

# Significant code, math, comparison, and currency operators.
_OPERATOR_RE = re.compile(
    r"\+\+|--|==|!=|<=|>=|&&|\|\||=>|->|<<|>>|"
    r"[<>+=*/^$€£¥₹]|"
    r"(?<=\s)-(?=\s)"
)

_BIG_O_RE = re.compile(r"\bo\s*\([^)]+\)")

# Directional & contrastive binary patterns that invert meaning when operands swap.
_FROM_TO_RE = re.compile(r"\bfrom\s+([^\W_]+)\s+to\s+([^\W_]+)")
_CONVERT_TO_RE = re.compile(
    r"\b(?:convert|translate|map|transform|change|migrate|export|move|send|copy|port)\s+"
    r"([^\W_]+)\s+to\s+([^\W_]+)"
)
_BINARY_OP_WORD_RE = re.compile(
    r"\b([^\W_]+)\s+(minus|divided\s+by|modulo|mod|before|after|faster\s+than|slower\s+than|"
    r"greater\s+than|less\s+than|bigger\s+than|smaller\s+than|older\s+than|newer\s+than|"
    r"instead\s+of|rather\s+than)\s+([^\W_]+)"
)
_BUT_NOT_RE = re.compile(r"\b([^\W_]+)\s+but\s+not\s+([^\W_]+)")

# Verbs after which "to" acts as a grammatical infinitive marker ("how to make")
# rather than a directional preposition ("to Redis").
_INFINITIVE_VERBS: frozenset[str] = frozenset(
    {
        "make",
        "create",
        "write",
        "build",
        "use",
        "get",
        "set",
        "run",
        "fix",
        "find",
        "do",
        "be",
        "have",
        "reverse",
        "sort",
        "parse",
        "deploy",
        "implement",
        "optimize",
        "reduce",
        "connect",
        "configure",
        "install",
        "delete",
        "remove",
        "start",
        "stop",
        "restart",
        "tie",
        "allocate",
        "explain",
        "handle",
        "avoid",
        "check",
        "compare",
        "test",
    }
)


def _normalize_text(text: str) -> str:
    s = text.lower().strip()
    for pat, repl in _CONTRACTIONS:
        s = pat.sub(repl, s)
    s = _THOUSANDS_RE.sub("", s)
    s = _LEADING_DOT_RE.sub(r"0.\1", s)
    return s


def _tokenize(normalized: str) -> list[str]:
    cleaned = _APOSTROPHE.sub("", normalized)
    return _WORD_RE.findall(cleaned)


def _extract_negations(tokens: list[str]) -> Counter[str]:
    return Counter(t for t in tokens if t in NEGATION_TOKENS)


def _extract_polarity(tokens: list[str]) -> Counter[str]:
    return Counter(t for t in tokens if t in POLARITY_TOKENS)


def _extract_numerics(normalized: str) -> list[str]:
    found: list[str] = []
    for match in _NUMERIC_TOKEN_RE.finditer(normalized):
        sign = match.group("sign") or ""
        prefix = (match.group("prefix") or "").lower()
        num = match.group("num").lower()
        unit = (match.group("unit") or "").lower()
        # Avoid treating "-foo" hyphenated word (prefix + no standalone minus) as negative sign
        if sign and prefix:
            sign = ""
        found.append(f"{sign}{prefix}{num}{unit}")
    return found


def _extract_operators(normalized: str) -> Counter[str]:
    ops = Counter(_OPERATOR_RE.findall(normalized))
    # Capture Big-O parenthesized expressions structurally ("o(n) and o(log n)" != "o(n log n)")
    big_os = [re.sub(r"\s+", " ", m.group(0)).strip() for m in _BIG_O_RE.finditer(normalized)]
    for expr in big_os:
        ops[expr] += 1
    return ops


def _extract_directional_relations(normalized: str) -> list[tuple[str, str, str]]:
    rels: list[tuple[str, str, str]] = []
    for m in _FROM_TO_RE.finditer(normalized):
        rels.append(("from_to", m.group(1), m.group(2)))
    for m in _CONVERT_TO_RE.finditer(normalized):
        rels.append(("to", m.group(1), m.group(2)))
    for m in _BINARY_OP_WORD_RE.finditer(normalized):
        op = re.sub(r"\s+", "_", m.group(2))
        rels.append((op, m.group(1), m.group(3)))
    for m in _BUT_NOT_RE.finditer(normalized):
        rels.append(("but_not", m.group(1), m.group(2)))
    return sorted(rels)


def _filter_content_tokens(tokens: list[str], ignored: frozenset[str]) -> set[str]:
    content: set[str] = set()
    for idx, tok in enumerate(tokens):
        if tok in ignored:
            continue
        # Treat "to" as framing ONLY when immediately followed by an infinitive verb ("how to make")
        if tok == "to" and idx + 1 < len(tokens) and tokens[idx + 1] in _INFINITIVE_VERBS:
            continue
        if _NUMERIC_TOKEN_RE.fullmatch(tok):
            continue
        content.add(tok)
    return content


def load_common_words(
    corpus_path: Path | None,
    *,
    min_doc_freq: float = 0.02,
) -> frozenset[str]:
    """Compute safe high-frequency framing words from golden_set.jsonl (ADR-0007).

    Restricted to ``_SAFE_CORPUS_FRAMING`` so technical/domain corpora can never
    poison domain nouns (``python``, ``database``, ``cache``, ``latency``, etc.).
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
        doc_counts.update(set(_tokenize(_normalize_text(prompt))))

    if total_docs == 0:
        return frozenset()

    cutoff = total_docs * min_doc_freq
    return frozenset(
        word
        for word, count in doc_counts.items()
        if count >= cutoff and word in _SAFE_CORPUS_FRAMING and word not in NEGATION_TOKENS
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
        if mode not in VALID_LEXICAL_MODES:
            raise ValueError(
                f"unknown lexical verifier mode {mode!r}; expected one of {sorted(VALID_LEXICAL_MODES)}"
            )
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
        # Never fail open on an empty or whitespace-only incoming query.
        if not query_prompt or not query_prompt.strip():
            return VerificationResult(
                allowed=False, reason="guard_block: empty_query", backend=self.name
            )
        # Fail open ONLY on exact "" legacy SQLite rows (pre-prompt_text migration, ADR-0007).
        if stored_prompt == "":
            return VerificationResult(allowed=True, backend=self.name)
        if not stored_prompt.strip():
            return VerificationResult(
                allowed=False, reason="guard_block: empty_stored_prompt", backend=self.name
            )

        stored_norm = _normalize_text(stored_prompt)
        query_norm = _normalize_text(query_prompt)

        stored_tokens = _tokenize(stored_norm)
        query_tokens = _tokenize(query_norm)

        # 1. Negation multiplicity constraint check
        stored_neg = _extract_negations(stored_tokens)
        query_neg = _extract_negations(query_tokens)
        if stored_neg != query_neg:
            diff = sorted((stored_neg - query_neg).keys() | (query_neg - stored_neg).keys())
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: negation_mismatch({','.join(diff)})",
                backend=self.name,
            )

        # 2. Polarity & temporal constraint check (enable/disable, before/after, asc/desc)
        stored_pol = _extract_polarity(stored_tokens)
        query_pol = _extract_polarity(query_tokens)
        if stored_pol != query_pol:
            diff = sorted((stored_pol - query_pol).keys() | (query_pol - stored_pol).keys())
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: polarity_mismatch({','.join(diff)})",
                backend=self.name,
            )

        # 3. Ordered numeric / version / unit / sign constraint check
        stored_nums = _extract_numerics(stored_norm)
        query_nums = _extract_numerics(query_norm)
        if stored_nums != query_nums:
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: numeric_mismatch({stored_nums}!={query_nums})",
                backend=self.name,
            )

        # 4. Symbolic operator / currency / code syntax constraint check
        stored_ops = _extract_operators(stored_norm)
        query_ops = _extract_operators(query_norm)
        if stored_ops != query_ops:
            diff = sorted((stored_ops - query_ops).keys() | (query_ops - stored_ops).keys())
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: operator_mismatch({','.join(diff[:6])})",
                backend=self.name,
            )

        # 5. Directional & contrastive operand-order relations
        stored_rels = _extract_directional_relations(stored_norm)
        query_rels = _extract_directional_relations(query_norm)
        if stored_rels != query_rels:
            return VerificationResult(
                allowed=False,
                reason=f"guard_block: directional_mismatch({stored_rels}!={query_rels})",
                backend=self.name,
            )

        if self.mode == "constraints_only":
            return VerificationResult(allowed=True, backend=self.name)

        # 6. Unicode lexical containment check
        ignored = (
            CONVERSATIONAL_STOPWORDS
            if self.mode == "full_containment"
            else self._common_words
        )
        stored_content = _filter_content_tokens(stored_tokens, ignored)
        query_content = _filter_content_tokens(query_tokens, ignored)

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
