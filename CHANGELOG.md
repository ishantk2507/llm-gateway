### 0.6.0 — Phase 6: Modular Semantic Cache Verifiers, Adversarial Hardening & Live Model Discovery

- **Modular verifier package (`src/llm_gateway/cache/verifiers/`):**
  - Unified async `CacheVerifier` protocol (`base.py`) with a single `GW_CACHE__VERIFIER_BACKEND` / `create_app(verifier_backend=...)` toggle across `none`, `lexical`, `cross_encoder`, and `onnx`.
  - L1 deterministic verifier (`lexical.py`): pure-Python (~0.01–0.05 ms) guard checking negation multiplicity/scope, polarity/temporal flips, ordered numerics/decimals/percentages/units/versions, math & code operators, directional operand swaps (`USD -> INR`), and Unicode/non-Latin scripts without corpus stopword poisoning.
  - L2 neural verifiers (`cross_encoder.py`, `onnx.py`) + two-stage `HybridVerifier` (`hybrid.py`): runs L1 hard constraints first, then joint cross-attention verification in a `ThreadPoolExecutor` with optional near-miss band promotion.
  - Cross-device reproducibility: declared `[project.optional-dependencies] onnx` in `pyproject.toml` (`uv sync --extra onnx`), mapped `GPTCache/albert-duplicate-onnx` to `albert-base-v2` tokenizer, enabled `token_type_ids`, prevented double-softmax on pre-normalized ONNX graphs, and added numerically stable softmax/clamping with non-finite rejection.
- **Cache safety & concurrency hardening (`policy.py`, `semantic.py`, `service.py`):**
  - Scoped exact and semantic cache keys by `system` prompt + `max_tokens` + `stop` to prevent cross-persona collisions.
  - Fixed `gpt-oss` / `openai/gpt-oss-*` cache family routing to `groq` instead of `openai`/`other`.
  - Serialized FAISS and SQLite access under `asyncio.Lock`, switched index persistence to cross-platform atomic temp-file + `os.replace`, scanned remaining top-k candidates after a verifier rejection, and closed the embedder executor in `aclose()`.
- **Expanded golden evaluation & red-team suite:**
  - Expanded `evals/cache_golden_set.jsonl` to 101 labeled pairs (61 adversarial + 40 paraphrases) and implemented `benchmarks/threshold_sweep.py` tracking Precision, Recall, **FPR**, **F0.5** (precision-weighted), **Macro F1**, and average verify latency across all backends.
  - Added 61 red-team edge-case tests (`tests/unit/test_adversarial_edge_cases.py`) + 20 verifier/toggle unit tests (`tests/unit/test_cache_verifier.py`) — all 81 passing.
- **Live multi-provider model discovery (ADR-0008):**
  - Added `DiscoveredModel` + `ProviderAdapter.list_models()` for **Google Gemini** (`nextPageToken` pagination), **OpenAI**, **Groq** (filtering inactive models + context windows), and **Anthropic** (`after_id` cursor pagination).
  - Added TTL-cached `ModelCatalog` (`providers/catalog.py`) + standalone CLI + OpenAI-compatible `GET /v1/models` endpoint (`?provider=...&chat_only=true&refresh=true`).
- **Codebase readability refactor & visual documentation:**
  - Decomposed `cache/verifiers/lexical.py` into `lexical_rules.py` (static rules/regexes), `lexical_extract.py` (stateless extractors), and a concise `lexical.py` orchestrator; refactored `main.py`, `api/routes_chat.py`, and `cache/semantic.py` into named stage helpers; added package overview docstrings to all subpackages and synchronized `__version__` to `0.6.0`.
  - Added [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) (full-project Mermaid flowchart, semantic-cache decision flowchart, 10-minute reading guide, and failure-mode map), [`docs/CODING_AGENT_INTEGRATION.md`](docs/CODING_AGENT_INTEGRATION.md) (future-scope design for Hermes, Claude Code, Aider, OpenCode, and Cursor), and [`docs/NOTEBOOKLM_VIDEO_BRIEF.md`](docs/NOTEBOOKLM_VIDEO_BRIEF.md) (NotebookLM Video Overview source pack, prompt, and storyboard).
- **Repository cleanup:** Removed 7 empty 0-byte placeholder stubs (`routes_embeddings.py`, `locustfile.py`, `DEMO.md`, `CONTRIBUTING.md`, `scripts/demo.sh`, `scripts/chaos.sh`, `scripts/seed_cache.py`), added MIT `LICENSE`, and updated `README.md` and `docs/BENCHMARKS.md` with measured data.

## Phase 5: hardening

- Circuit breakers per provider (closed → open at ≥50% of a full 20-outcome
  window → 30s cooldown → half-open probes), epoch-based stale-outcome
  dropping, wired into the fallback walker: open circuits are skipped, not
  hammered — the fix for the live "gemini tax" finding.
- API-key auth (SHA-256 hash compare, fail-closed) + Redis token-bucket rate
  limiting (fail-open on Redis loss) on /v1/chat/completions; 401/429
  OpenAI-style envelopes with Retry-After.
- Outcome semantics: one breaker sample per with_retries conclusion;
  ProviderRejected counts as success (coherent rejection = alive provider —
  an invalid key never trips, documented).
- /v1/health reports per-provider breaker state — request-outcome truth, not
  endpoint truth. /v1/chaos/providers/{name}/kill|revive (mock targets only,
  dev/test only). Chaos suite: kill → trip → transparent failover → cooldown
  → probe close, all-dead → fail-loud 503.
- Grafana breaker panel live; RUNBOOK seeded with the hardening failure modes.
- Demo moment: `make chaos` — watch 502s become 503 "circuits open" become
  200s as the breaker protects, fails loud, and recovers.

### 0.5.0 — Phase 4: observability
- data/pricing.yaml + pricing.py: published per-Mtok rates (source-date,provider-tagged, dormant openai/anthropic rows) × provider-reported usage. Unmatched models are never a silent zero — priced=false + a warning.
- Prometheus layer at /v1/metrics: requests by provider/tier/status/cache,cache hits by layer, spend, spend saved by cache, latency histogram.Instruments registered at module import (single-worker design — no multiproc).
- Request/cost persistence (SQLAlchemy, SQLite local / Postgres in compose):one row per request INCLUDING error rows, plus daily aggregates keyed(date, provider, tier). request_id correlates log line ↔ DB row ↔ metric.Observability failures never break the request path — enforced and tested.
- Middleware is the single observation point: one shared field dict →log line + metric + DB row, three projections of one record.
- Grafana dashboard (8 panels, auto-provisioned at :3001) — the breaker panelis reserved and empty until Phase 5, by design.
- Demo moment: one real Groq request logs a real cost_usd; the same requesttwice shows cost_saved_usd equal to what the first one spent; :9090 showsthe gateway target UP for the first time.

### 0.4.1 — Gemini adapter (third dialect)
- Native Gemini adapter behind the same ProviderAdapter seam — no route,router, or tier-mapping changes; the registry and data/tiers.yaml (whichalready listed gemini rows) activate it the moment GEMINI_API_KEY is set.
- Dialect translation in normalizer.py: system → systemInstruction,assistant → model role, parts structure, generationConfig mapping,finishReason/usageMetadata remapping. Model lives in the URL path.
- Safety-blocked responses (200 with no candidates) surface asProviderRejected — not retried, but the fallback chain can still serve.
- Zero routing-layer changes — the adapter pattern's payoff, third time.
- Demo moment: a real cloud provider behind the gateway at zero cost; killthe 
key and watch requests fall through to local/mock transparently.
- Agent compatibility: LangChain smoke test proving third-party harnesses
  route through the gateway unmodified; ADR-0008 (dynamic model catalog)
  and the Phase 6 agent-compatibility roadmap (streaming + tool passthrough)
  documented.


### 0.4.0 — Phase 3: cost-aware routing
- Rule-based tier classifier (ADR-0001): features → first-match rules indata/keywords.yaml (word-boundary keyword matching, token bounds, codeand structured-data signals). Every decision logs rule_fired.
- Tier→provider mapping in data/tiers.yaml: cost-ordered chains, emptytiers escalate up silently, total absence falls back loudly; dormantentries activate when keys/models register.
- Resolution order: X-Routing-Strategy header > explicit model pin >classifier. Model pins (gpt-/claude-/llama*/...) preserve 502 semantics.
- Local open-source models via Ollama/vLLM/LM Studio (LocalAdapter — anOpenAIAdapter named honestly), zero credentials, zero cost.
- Golden-set eval: labeling rubric + hand-labeled prompts + make evalwriting docs/ROUTER_EVAL.md with confusion matrix, per-tier P/R, macro F1,and misclassification analysis.
- Demo moment: "Hello, gateway." → cheap/greeting · "Explain the circuitbreaker pattern..." → standard/explain_concept · "Write a Pythonfunction..." → premium/code_task — each visible in x-routing-tier andthe log line's rule_fired.

### 0.3.0 — Phase 2: the two-layer cache
- Exact layer: SHA-256(normalized prompt + family + temp bucket) → Redis, TTL-native.
- Semantic layer: FAISS IndexIDMap2(IndexFlatIP), cosine ≥ 0.95, SQLite payloadstore, lazy expiry, capacity eviction, persist-on-write -(ADR-0005).
- Policy gates: single-turn, temperature ≤ 0.3, no tools, non-streaming (ADR-0003).Near-miss band [0.85, 0.95) logged as threshold calibration data.
- X-Cache: bypass header; POST /v1/cache/invalidate (by prompt_hash, bymodel_family, or flush); cache feature-flagged end to end.
- Adversarial cache-correctness suite against the REAL embedding model —similar prompts with different answers must never cross-hit.
- Demo moment: same question twice → second response in milliseconds at$0.0000; paraphrase hits semantically; "circuit breaker pattern" vs "homeelectrical wiring" correctly misses.

### 0.2.0 — Phase 1: multi-provider reality
- OpenAI + Anthropic adapters behind one ProviderAdapter seam; all dialecttranslation (system extraction, max_tokens defaulting, stop_sequences,response remapping) concentrated in providers/normalizer.py — theparameter whitelist is enforced there and contract-tested from the outside.
- Reliability layer: retries with full jitter (3 total attempts), per-attemptand total timeout budgets, ordered fallback chains. Adapters make exactlyone attempt — retry and fallback live above them.
- Failure semantics made mechanical: pinned-provider failure → 502;whole-chain exhaustion → 503 fail-loud (ADR-0004); budget death → 504.
- Contract tests with respx + committed fixtures — the suite stays offline,in CI and locally, at zero cost.
- Demo moment: kill the primary provider (dead port) under the officialOpenAI SDK — the request still succeeds via fallback; x-provider-usedshows who served it.

### 0.1.0 — Phase 0: the path works
- OpenAI-compatible /v1/chat/completions served end-to-end via MockProvider(ADR-0006) — zero credentials required.
- OpenAI-style error envelope on every failure path, including theFastAPI-validation 422 → 400 fix.
- One structured log line per request from request #1 (request_id, provider,tokens, latency, cost placeholder).
/v1/health with per-provider status; the four contract headers(x-cache-hit, x-provider-used, x-routing-tier, x-cost-usd) on everycompletion.
- Demo moment: point the official OpenAI SDK at localhost:8000/v1 with noAPI keys and get a completion back.


