# LLM Gateway — Architecture & Codebase Map

> A visual walkthrough of every module in `llm-gateway`, how a request moves from client to provider (or `$0` cache hit), and where to start reading the codebase.

---

## 1. Full-Project System Flowchart

This diagram maps the entire repository — runtime request pipeline, admin/discovery endpoints, pluggable verification stack, data stores, and offline evaluation harnesses.

```mermaid
flowchart TD
    Client(("API Clients / OpenAI SDK / Coding Agents"))

    subgraph API["1. HTTP API Boundary (src/llm_gateway/api/)"]
        App["main.py — create_app() & Lifespan Wiring"]
        Middleware["observability/logging.py — RequestLoggingMiddleware"]
        Gate["dependencies.py — API Key Auth & Rate Limit Gate"]
        ChatRoute["routes_chat.py — POST /v1/chat/completions"]
        AdminRoute["routes_admin.py — /v1/models, /v1/health, /metrics, /v1/costs, /v1/cache"]
        Schemas["schemas/openai_api.py & errors.py — Contracts & Error Handlers"]
    end

    subgraph CACHE["2. Two-Layer Cache & Verifiers (src/llm_gateway/cache/)"]
        Policy["policy.py — Cacheability, Normalization, System/Param Scoping"]
        CacheSvc["service.py — CacheService Orchestrator"]
        Exact["exact.py — Layer 1 SHA-256 Exact Cache"]
        Embedder["embedder.py — MiniLM-L6-v2 in ThreadPoolExecutor"]
        Semantic["semantic.py — Layer 2 FAISS IndexIDMap2 + SQLite Store"]

        subgraph VERIFIERS["Pluggable Verifiers (cache/verifiers/)"]
            VFactory["__init__.py — build_verifier() Env & Test Toggle"]
            VLex["lexical.py + lexical_extract.py + lexical_rules.py (L1 Guard, ~0.11ms)"]
            VCross["cross_encoder.py (L2 PyTorch Cross-Encoder, ~65ms)"]
            VOnnx["onnx.py (L2 ONNX Runtime Cross-Encoder, ~47ms)"]
            VHybrid["hybrid.py (L1 -> L2 Cascade + Near-Miss Promotion)"]
        end
    end

    subgraph ROUTER["3. Deterministic Complexity Router (src/llm_gateway/router/)"]
        Features["features.py — Structural & Keyword Signals"]
        Classifier["classifier.py — YAML Rule Evaluator (0.940 Macro F1)"]
        Mapping["mapping.py — Tier Chains & Explicit Model Pins"]
        RouterYAML[("config/router_keywords.yaml & tiers.yaml")]
    end

    subgraph RELIABILITY["4. Resilience & Rate Limiting (src/llm_gateway/reliability/)"]
        RateLimit["rate_limiter.py — Fail-Open Redis Token Bucket"]
        Breaker["circuit_breaker.py — CLOSED / OPEN / HALF_OPEN Board"]
        Retry["retry.py — Backoff + Jitter inside TimeoutBudget"]
        Fallback["fallback.py — Ordered Provider Chain Walker"]
    end

    subgraph PROVIDERS["5. Providers & Live Discovery (src/llm_gateway/providers/)"]
        Registry["base.py — ProviderAdapter, DiscoveredModel, ProviderRegistry"]
        Catalog["catalog.py — TTL-Cached ModelCatalog & CLI"]
        Normalizer["normalizer.py — OpenAI Response Normalization"]
        Vendors["Adapters: OpenAI · Anthropic · Gemini · Groq · Local · Mock"]
    end

    subgraph OBSERVABILITY["6. Observability & Persistence (src/llm_gateway/observability/)"]
        Pricing["pricing.py — config/pricing.yaml Cost Attribution"]
        Metrics["metrics.py — Prometheus Counters, Histograms, Breaker Gauges"]
        Repo["repository.py — Async SQLAlchemy Request Logs"]
    end

    subgraph STORES["7. Infrastructure & Storage"]
        Redis[("Redis — Exact Cache & Rate-Limit Buckets")]
        FaissSQLite[("Local Disk — FAISS Index + SQLite Payloads")]
        DB[("SQLite (dev) / PostgreSQL (compose) — Request & Cost Logs")]
        Grafana["Prometheus + Grafana Dashboards"]
    end

    subgraph OFFLINE["8. Offline Evals & Benchmarks (evals/ & benchmarks/)"]
        RouterEval["evals/run_router_eval.py — 1,154 Prompts -> docs/ROUTER_EVAL.md"]
        CacheSweep["benchmarks/threshold_sweep.py — 101 Pairs -> benchmarks/results/"]
    end

    Client -->|"HTTP Request"| Middleware
    Middleware --> App
    App --> ChatRoute
    App --> AdminRoute
    ChatRoute --> Gate
    Gate --> RateLimit
    RateLimit --> Redis
    ChatRoute --> Schemas

    ChatRoute -->|"1. Cacheable & no bypass"| CacheSvc
    CacheSvc --> Policy
    CacheSvc -->|"Layer 1"| Exact
    Exact --> Redis
    Exact -.->|"Exact Hit (~1ms, $0)"| ChatRoute

    CacheSvc -->|"Layer 1 Miss -> Layer 2"| Semantic
    Semantic --> Embedder
    Semantic --> FaissSQLite
    Semantic --> VFactory
    VFactory --> VLex
    VFactory --> VCross
    VFactory --> VOnnx
    VFactory --> VHybrid
    VHybrid --> VLex
    VHybrid --> VCross
    VHybrid --> VOnnx
    Semantic -.->|"Verified Semantic Hit ($0)"| ChatRoute

    ChatRoute -->|"2. Cache Miss"| Mapping
    Mapping --> Classifier
    Classifier --> Features
    Classifier --> RouterYAML
    Mapping -->|"3. Ordered Provider Chain"| Fallback

    Fallback --> Breaker
    Fallback --> Retry
    Fallback --> Registry
    Registry --> Vendors
    Vendors --> Normalizer
    Normalizer -->|"OpenAI Response"| ChatRoute
    ChatRoute -.->|"4. Write-Through on Success"| CacheSvc

    AdminRoute --> Catalog
    Catalog --> Registry
    AdminRoute --> CacheSvc
    AdminRoute --> Metrics
    AdminRoute --> Repo

    ChatRoute --> Pricing
    Middleware --> Metrics
    Middleware --> Repo
    Metrics --> Grafana
    Repo --> DB

    RouterEval -.-> Classifier
    CacheSweep -.-> VFactory
    CacheSweep -.-> Embedder
```

---

## 2. Semantic Cache & Verification Decision Flow

Why `llm-gateway` separates **retrieval** (FAISS cosine similarity) from **equivalence verification** (L1 lexical + optional L2 neural cross-encoder): cosine similarity measures topic overlap, not whether the cached answer is safe to reuse.

```mermaid
flowchart TD
    Req["Incoming ChatCompletionRequest"] --> Gate{"policy.is_cacheable()?\n(single-turn, temp <= 0.2, no bypass)"}
    Gate -- No --> Upstream["Skip Cache -> Route to Provider"]
    Gate -- Yes --> Scope["Normalize prompt + compute family/system/param scope"]
    Scope --> L1Exact{"Exact Cache (Redis)\nSHA-256 hit?"}
    L1Exact -- Hit --> HitZero["Return Cached Response\n$0 cost · x-cache-hit: true"]
    L1Exact -- Miss --> Embed["MiniLM-L6-v2 Embedder\n(off event loop via ThreadPoolExecutor)"]
    Embed --> Faiss["FAISS IndexIDMap2 Top-K Search\n(under asyncio.Lock)"]
    Faiss --> Filter["Filter by exact family+scope\nLazy-purge expired TTL rows\nStop below near_miss_floor"]
    Filter --> HasCand{"Any candidates\n>= near_miss_floor?"}
    HasCand -- No --> Miss["Cache Miss -> Route to Provider"]
    HasCand -- Yes --> Loop["Next Candidate (score descending)"]

    Loop --> Band{"score >= similarity_threshold?"}
    Band -- Yes --> VerifierCheck{"Verifier enabled?\n(lexical / cross_encoder / onnx)"}
    VerifierCheck -- "No (backend=none)" --> HitZero
    VerifierCheck -- Yes --> RunVer["verifier.verify(stored, query)"]
    RunVer -- "Allowed" --> HitZero
    RunVer -- "Blocked (guard_reason)" --> More1{"More candidates\nin Top-K?"}
    More1 -- Yes --> Loop
    More1 -- No --> NearMiss["Record near_miss + guard_block\n-> Route to Provider"]

    Band -- "No (in near-miss band)" --> Promo{"Verifier supports\nnear-miss promotion?\n(hybrid L1 -> L2)"}
    Promo -- No --> NearMiss
    Promo -- Yes --> RunPromo["Run L1 Lexical -> L2 Neural"]
    RunPromo -- "Allowed (Promoted!)" --> HitZero
    RunPromo -- "Rejected" --> More2{"More candidates\nin Top-K?"}
    More2 -- Yes --> Loop
    More2 -- No --> NearMiss
```

---

## 3. 10-Minute Codebase Reading Guide

If you are opening `llm-gateway` for the first time, read the files in this order:

| Step | Subsystem | Start Here | Supporting Files | What You Learn |
|---|---|---|---|---|
| 1 | **Entrypoint & Config** | `src/llm_gateway/main.py` | `config.py` | How `create_app()` wires providers, router, cache, breakers, rate limiter, and clean shutdown. |
| 2 | **Request Lifecycle** | `src/llm_gateway/api/routes_chat.py` | `api/dependencies.py`, `schemas/openai_api.py`, `schemas/errors.py` | The 6-step `POST /v1/chat/completions` pipeline, `$0` cache return path, and `x-*` contract headers. |
| 3 | **Two-Layer Cache** | `src/llm_gateway/cache/service.py` | `policy.py`, `exact.py`, `semantic.py`, `embedder.py` | Cacheability rules, system/parameter scoping, Redis exact hits, and locked FAISS + SQLite lookup. |
| 4 | **Equivalence Verifiers** | `src/llm_gateway/cache/verifiers/__init__.py` | `base.py`, `lexical.py`, `lexical_extract.py`, `lexical_rules.py`, `cross_encoder.py`, `onnx.py`, `hybrid.py` | How `GW_CACHE__VERIFIER_BACKEND` swaps L1 lexical rules and L2 neural models behind one interface. |
| 5 | **Complexity Router** | `src/llm_gateway/router/mapping.py` | `features.py`, `classifier.py`, `config/router_keywords.yaml`, `config/tiers.yaml` | How prompts map to `CHEAP` / `STANDARD` / `PREMIUM` chains with zero ML inference latency. |
| 6 | **Resilience Layer** | `src/llm_gateway/reliability/fallback.py` | `circuit_breaker.py`, `retry.py`, `rate_limiter.py` | Shared `TimeoutBudget`, exponential backoff, circuit-breaker admission, and fail-open rate limiting. |
| 7 | **Providers & Discovery** | `src/llm_gateway/providers/base.py` | `catalog.py`, `normalizer.py`, `*_adapter.py` | Unified `ProviderAdapter` contract, OpenAI schema normalization, and live `/v1/models` catalog discovery. |
| 8 | **Observability** | `src/llm_gateway/observability/logging.py` | `metrics.py`, `pricing.py`, `repository.py` | Single middleware observation point: structured JSON logs, Prometheus metrics, cost math, and DB writes. |
| 9 | **Proof & Evals** | `benchmarks/threshold_sweep.py` | `evals/run_router_eval.py`, `evals/cache_golden_set.jsonl`, `tests/unit/test_adversarial_edge_cases.py` | How every accuracy, FPR, F0.5, and latency claim is reproduced from committed datasets. |

---

## 4. State Ownership & Failure Modes

| Component | Backed By | Owned State | Behavior If Unavailable |
|---|---|---|---|
| **Exact Cache** | Redis | `sha256(family:scope:prompt)` -> serialized `ChatCompletionResponse` (TTL) | Logs warning, fails open (treated as cache miss). |
| **Rate Limiter** | Redis | Per-API-key token bucket (`rpm` + `burst`) | Logs `rate_limiter_unavailable`, fails open so traffic continues. |
| **Semantic Cache** | Local FAISS + SQLite | L2-normalized MiniLM vectors (`IndexIDMap2`) + prompt text & payloads | Single-worker `asyncio.Lock` + atomic `os.replace` on index writes; requires `GW_APP__WORKERS=1`. |
| **Circuit Breakers** | Process Memory | Rolling window failure rates (`CLOSED` / `OPEN` / `HALF_OPEN`) per provider | Open circuits are skipped; if all circuits open, fails loud with `503 AllProvidersDown` (ADR-0004). |
| **Request Logs** | SQLite (dev) / PostgreSQL (compose) | Request latency, tier, cache hit/miss, tokens, `cost_usd`, `cost_saved_usd` | Non-blocking write from middleware; DB outage logs error without breaking completions. |
| **Model Catalog** | Process Memory (TTL Cache) | Live `list_models()` results from configured providers | Per-provider errors are isolated in `/v1/models` `errors` map; healthy providers still return models. |
