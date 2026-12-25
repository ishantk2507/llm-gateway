"""Static lexical rules, token sets, and compiled regexes for L1 verification.

Kept in a dedicated data module so ``lexical_extract.py`` and ``lexical.py``
stay focused on extraction logic and decision flow.
"""

from __future__ import annotations

import re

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

# High-signal polarity & temporal antonyms checked even in constraints_only.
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

# Corpus-learned common words are bounded to safe English framing words so a
# tech-heavy golden set can never strip domain nouns (python, cache, latency...).
SAFE_CORPUS_FRAMING: frozenset[str] = CONVERSATIONAL_STOPWORDS | frozenset(
    {"answer", "detail", "details", "example", "examples", "question", "short"}
)

# Verbs after which "to" acts as an infinitive marker ("how to make") rather
# than a directional preposition ("to Redis").
INFINITIVE_VERBS: frozenset[str] = frozenset(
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

# Standard English contraction expansions (applied before tokenization).
CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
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

THOUSANDS_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
LEADING_DOT_RE = re.compile(r"(?<![\w.])\.(\d+)")
APOSTROPHE_RE = re.compile(r"['\u2019]")

# Unicode tokenization: CJK characters split individually; hyphens split so
# "non-blocking" -> ["non", "blocking"] and "no-cache" -> ["no", "cache"].
_CJK_RANGE = r"\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\uac00-\ud7af"
WORD_RE = re.compile(
    rf"[{_CJK_RANGE}]|[^\W_{_CJK_RANGE}]+(?:\.[^\W_{_CJK_RANGE}]+)*",
    re.UNICODE,
)

# Ordered numeric, version, scientific-notation, unit, and signed-number pattern.
NUMERIC_TOKEN_RE = re.compile(
    r"(?<![a-z0-9_.])"
    r"(?P<sign>-)?"
    r"(?P<prefix>[a-z]+)?"
    r"(?P<num>\d+(?:\.\d+)*(?:e[+-]?\d+)?)"
    r"(?P<unit>%|[a-z]+)?"
    r"(?![a-z0-9_.])",
    re.IGNORECASE,
)

# Significant math, comparison, code, and currency operators.
OPERATOR_RE = re.compile(
    r"\+\+|--|==|!=|<=|>=|&&|\|\||=>|->|<<|>>|"
    r"[<>+=*/^$€£¥₹]|"
    r"(?<=\s)-(?=\s)"
)
BIG_O_RE = re.compile(r"\bo\s*\([^)]+\)")

# Directional & contrastive binary patterns that invert meaning when operands swap.
FROM_TO_RE = re.compile(r"\bfrom\s+([^\W_]+)\s+to\s+([^\W_]+)")
CONVERT_TO_RE = re.compile(
    r"\b(?:convert|translate|map|transform|change|migrate|export|move|send|copy|port)\s+"
    r"([^\W_]+)\s+to\s+([^\W_]+)"
)
BINARY_OP_WORD_RE = re.compile(
    r"\b([^\W_]+)\s+(minus|divided\s+by|modulo|mod|before|after|faster\s+than|slower\s+than|"
    r"greater\s+than|less\s+than|bigger\s+than|smaller\s+than|older\s+than|newer\s+than|"
    r"instead\s+of|rather\s+than)\s+([^\W_]+)"
)
BUT_NOT_RE = re.compile(r"\b([^\W_]+)\s+but\s+not\s+([^\W_]+)")
