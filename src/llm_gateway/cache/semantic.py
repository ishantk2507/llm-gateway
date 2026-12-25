"""Layer 2 — semantic paraphrase matching (ADR-0005).

FAISS IndexIDMap2(IndexFlatIP) holds L2-normalized vectors (inner product ==
cosine); SQLite holds payloads keyed by faiss_id so entries can expire and be
deleted — the IDMap exists precisely because a bare FlatIP cannot remove.

Lookup walks top-k, skipping wrong-family and lazily-expired rows: the first
VALID candidate decides — ≥ threshold is a hit, the [floor, threshold) band is
a near-miss (the service logs it as calibration data), below the floor is a
miss and nothing lower can qualify (scores sort descending).
"""

from __future__ import annotations

import asyncio
import os
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import faiss
import numpy as np

from llm_gateway.cache.embedder import Embedder
from llm_gateway.cache.verifiers import CacheVerifier, VerifierBackend, build_verifier
from llm_gateway.config import CacheSettings
from llm_gateway.schemas.openai_api import ChatCompletionResponse

TOP_K = 8

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cache_entries (
    faiss_id      INTEGER PRIMARY KEY,
    prompt_hash   TEXT NOT NULL,
    model_family  TEXT NOT NULL,
    response_json TEXT NOT NULL,
    created_at    REAL NOT NULL,
    expires_at    REAL NOT NULL,
    prompt_text   TEXT NOT NULL DEFAULT ''
)
"""

SemanticStatus = Literal["hit", "near_miss", "miss"]


@dataclass
class SemanticResult:
    status: SemanticStatus
    similarity: float | None = None
    response: ChatCompletionResponse | None = None
    near_miss_reason: str | None = None
    guard_reason: str | None = None


@dataclass(frozen=True)
class _Candidate:
    """A FAISS neighbor that passed family and TTL filtering."""

    score: float
    response_json: str
    stored_prompt: str


class SemanticCache:
    def __init__(
        self,
        embedder: Embedder,
        *,
        index_path: Path,
        db_path: Path,
        settings: CacheSettings,
        dimension: int = 384,
        verifier: CacheVerifier | None = None,
        verifier_backend: VerifierBackend | str | None = None,
    ) -> None:
        self._embedder = embedder
        self._settings = settings
        self._index_path = Path(index_path)
        self._lock = asyncio.Lock()  # serializes FAISS index & SQLite access safely
        self._verifier: CacheVerifier | None = (
            verifier
            if verifier is not None
            else build_verifier(settings, backend_override=verifier_backend)
        )

        db_path = Path(db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._index_path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(db_path, check_same_thread=False)
        self._db.execute(_SCHEMA)
        self._ensure_prompt_text_column()
        self._db.commit()

        if self._index_path.exists():
            self._index = faiss.read_index(str(self._index_path))
        else:
            self._index = faiss.IndexIDMap2(faiss.IndexFlatIP(dimension))
        self._next_id = self._max_id() + 1

    # ── lookup ─────────────────────────────────────────────────────────────

    async def lookup(self, prompt: str, family: str) -> SemanticResult:
        """Return the highest-scoring verified semantic match, a near-miss, or a miss.

        FAISS + SQLite reads run under `self._lock`; candidate verification
        runs outside the lock so neural L2 verifiers never block concurrent I/O.
        """
        vector = await self._embedder.embed(prompt)
        now = time.time()

        async with self._lock:
            candidates = await self._collect_candidates_locked(vector, family, now)

        first_near_miss: SemanticResult | None = None
        for candidate in candidates:
            hit, near_miss = await self._evaluate_candidate(candidate, prompt)
            if hit is not None:
                return hit
            if first_near_miss is None and near_miss is not None:
                first_near_miss = near_miss

        return first_near_miss if first_near_miss is not None else SemanticResult("miss")

    async def _collect_candidates_locked(
        self, vector: np.ndarray, family: str, now: float
    ) -> list[_Candidate]:
        """Search FAISS top-K, filter by family/TTL, lazily purge expired rows."""
        if self._index.ntotal == 0:
            return []

        scores, ids = await asyncio.to_thread(self._search, vector)
        candidates: list[_Candidate] = []
        expired_ids: list[int] = []

        for score, faiss_id in zip(scores[0], ids[0], strict=True):
            if faiss_id == -1:
                continue
            row = self._fetch_row(int(faiss_id))
            if row is None:
                continue  # index/db drift — skip rather than crashing
            _, row_family, response_json, _, expires_at, stored_prompt = row
            if row_family != family:
                continue
            if expires_at <= now:
                expired_ids.append(int(faiss_id))
                continue
            if float(score) < self._settings.near_miss_floor:
                break  # scores sort descending — nothing lower can qualify
            candidates.append(_Candidate(float(score), response_json, stored_prompt))

        if expired_ids:
            self._remove_ids_locked(expired_ids)

        return candidates

    async def _evaluate_candidate(
        self, candidate: _Candidate, query_prompt: str
    ) -> tuple[SemanticResult | None, SemanticResult | None]:
        """Verify one candidate and return `(hit, near_miss)`."""
        score = candidate.score
        above_threshold = score >= self._settings.similarity_threshold

        # High-similarity candidate: accept directly if no verifier, or verify first.
        if above_threshold:
            if self._verifier is not None and candidate.stored_prompt:
                verdict = await self._verifier.verify(
                    candidate.stored_prompt, query_prompt, similarity=score
                )
                if not verdict.allowed:
                    return None, SemanticResult(
                        "near_miss",
                        score,
                        near_miss_reason=f"verifier_reject:{verdict.backend}",
                        guard_reason=verdict.reason,
                    )
            return (
                SemanticResult(
                    "hit",
                    score,
                    ChatCompletionResponse.model_validate_json(candidate.response_json),
                ),
                None,
            )

        # Ambiguous near-miss band [near_miss_floor, similarity_threshold):
        # neural/hybrid verifiers may promote a true paraphrase here.
        if (
            self._verifier is not None
            and self._verifier.supports_near_miss_promotion
            and candidate.stored_prompt
        ):
            verdict = await self._verifier.verify(
                candidate.stored_prompt, query_prompt, similarity=score
            )
            if verdict.allowed:
                return (
                    SemanticResult(
                        "hit",
                        score,
                        ChatCompletionResponse.model_validate_json(candidate.response_json),
                    ),
                    None,
                )
            return None, SemanticResult(
                "near_miss",
                score,
                near_miss_reason=f"verifier_reject:{verdict.backend}",
                guard_reason=verdict.reason,
            )

        return None, SemanticResult("near_miss", score, near_miss_reason="threshold_band")

    # ── store ──────────────────────────────────────────────────────────────

    async def store(
        self, prompt: str, family: str, prompt_hash: str, response: ChatCompletionResponse
    ) -> None:
        vector = await self._embedder.embed(prompt)
        async with self._lock:
            if self._index.ntotal >= self._settings.max_semantic_entries:
                self._evict_oldest_locked()
            faiss_id = self._next_id
            self._next_id += 1
            now = time.time()
            self._insert_row(
                faiss_id,
                prompt_hash,
                family,
                response.model_dump_json(),
                now,
                now + self._settings.semantic_ttl_seconds,
                prompt,
            )
            self._index.add_with_ids(
                np.reshape(vector, (1, -1)), np.asarray([faiss_id], dtype=np.int64)
            )
            self._write_index_atomic()

    # ── invalidation ──────────────────────────────────────────────────────

    async def remove_by_prompt_hash(self, target: str) -> int:
        async with self._lock:
            ids = self._ids_matching(
                "SELECT faiss_id FROM cache_entries WHERE prompt_hash = ?",
                (target,),
            )
            return self._remove_ids_locked(ids)

    async def remove_by_family(self, family: str) -> int:
        async with self._lock:
            # Match both bare family ("openai") and system-scoped ("openai:<hash>")
            ids = self._ids_matching(
                "SELECT faiss_id FROM cache_entries WHERE model_family = ? OR model_family LIKE ?",
                (family, f"{family}:%"),
            )
            return self._remove_ids_locked(ids)

    async def flush_all(self) -> int:
        async with self._lock:
            ids = self._ids_matching("SELECT faiss_id FROM cache_entries", ())
            return self._remove_ids_locked(ids)

    # ── internals ──────────────────────────────────────────────────────────

    def _ensure_prompt_text_column(self) -> None:
        cols = {row[1] for row in self._db.execute("PRAGMA table_info(cache_entries)").fetchall()}
        if "prompt_text" not in cols:
            self._db.execute(
                "ALTER TABLE cache_entries ADD COLUMN prompt_text TEXT NOT NULL DEFAULT ''"
            )

    def _write_index_atomic(self) -> None:
        tmp_path = self._index_path.with_suffix(self._index_path.suffix + ".tmp")
        faiss.write_index(self._index, str(tmp_path))
        os.replace(tmp_path, self._index_path)

    async def aclose(self) -> None:
        if self._verifier is not None:
            await self._verifier.aclose()
        await self._embedder.aclose()
        async with self._lock:
            self._write_index_atomic()
            self._db.close()

    def _remove_ids_locked(self, ids: list[int]) -> int:
        if not ids:
            return 0
        self._index.remove_ids(np.asarray(ids, dtype=np.int64))
        self._delete_rows(ids)
        self._write_index_atomic()
        return len(ids)

    def _evict_oldest_locked(self) -> None:
        row = self._db.execute(
            "SELECT faiss_id FROM cache_entries ORDER BY created_at ASC LIMIT 1"
        ).fetchone()
        if row:
            self._remove_ids_locked([int(row[0])])

    def _search(self, vector: np.ndarray):
        k = min(TOP_K, self._index.ntotal)
        return self._index.search(np.reshape(vector, (1, -1)).astype(np.float32), k)

    def _max_id(self) -> int:
        row = self._db.execute("SELECT COALESCE(MAX(faiss_id), -1) FROM cache_entries").fetchone()
        return int(row[0])

    def _fetch_row(self, faiss_id: int):
        return self._db.execute(
            "SELECT prompt_hash, model_family, response_json, created_at, expires_at, prompt_text "
            "FROM cache_entries WHERE faiss_id = ?",
            (faiss_id,),
        ).fetchone()

    def _insert_row(
        self, faiss_id, prompt_hash, family, response_json, created, expires, prompt_text
    ):
        self._db.execute(
            "INSERT INTO cache_entries VALUES (?, ?, ?, ?, ?, ?, ?)",
            (faiss_id, prompt_hash, family, response_json, created, expires, prompt_text),
        )
        self._db.commit()

    def _delete_rows(self, ids: list[int]):
        self._db.executemany("DELETE FROM cache_entries WHERE faiss_id = ?", [(i,) for i in ids])
        self._db.commit()

    def _ids_matching(self, query: str, params: tuple) -> list[int]:
        return [int(r[0]) for r in self._db.execute(query, params).fetchall()]
