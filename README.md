<div align="center">

# LLM Gateway

**One OpenAI-compatible endpoint. Multiple providers. Two-layer semantic caching with pluggable L1/L2 verification. Cost-aware routing. Circuit breakers with transparent fallback.**

[![CI](https://github.com/ishantk2507/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/ishantk2507/llm-gateway/actions)
[![Python](https://img.shields.io/badge/python-3.12%2B-%233776AB)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)]()

*Every claim on this page is backed by a benchmark in [`benchmarks/results/`](benchmarks/results/), an evaluation in [`docs/ROUTER_EVAL.md`](docs/ROUTER_EVAL.md), or a test in [`tests/`](tests/).*

</div>

---

## The Problem

Teams calling LLM APIs directly hit three walls:

1. **No unified interface** — OpenAI, Anthropic, Google Gemini, Groq, and local Ollama models all speak different dialects.
2. **Naive semantic caching leaks wrong answers** — bi-encoder cosine similarity measures *topic overlap*, not *answer equivalence* (e.g., `"reverse a linked list"` vs. `"reverse a doubly linked list"` scores **0.96 cosine** with MiniLM).
3. **No visibility or resilience** — spend, latency, and upstream outages are invisible until requests fail.

LLM Gateway puts one OpenAI-compatible proxy in front of all providers with an exact+semantic cache guarded by pluggable L1/L2 verifiers, a deterministic cost-aware complexity router, circuit breakers with budgeted fallback, live multi-provider model discovery (`/v1/models`), and full Prometheus/SQLAlchemy observability.

## Measured Results

| Metric | Measured Result | Reproduce With |
|---|---|---|
| Complexity router accuracy (`evals/golden_set.jsonl`, 1,154 prompts) | **0.940 Macro F1** (cheap 0.93 · std 0.93 · prem 0.96) | `uv run python evals/run_router_eval.py` |
| Semantic cache baseline (`cosine_only` @ 0.95, 101-pair sweep) | **34.43% FPR** (21 wrong hits), 65.00% recall, 57.02% F0.5 | `uv run python benchmarks/threshold_sweep.py --backend all` |
| Semantic cache + L1 guard (`cosine` @ 0.88–0.90 + `lexical`) | **0.00% FPR**, **87.50% recall**, **97.22% F0.5**, **0.112 ms** avg | `uv run python benchmarks/threshold_sweep.py --backend all` |
| Semantic cache + L2 PyTorch Cross-Encoder (`quora-distilroberta-base` @ 0.90) | 6.56% FPR, 72.50% recall, 84.30% F0.5, 65.09 ms avg | `uv run python benchmarks/threshold_sweep.py --backend cross_encoder` |
| Semantic cache + L2 ONNX Cross-Encoder (`albert-duplicate-onnx` @ 0.90) | 8.20% FPR, **90.00% recall**, 88.24% F0.5, **46.89 ms** (~1.4x faster) | `uv sync --extra onnx && uv run python benchmarks/threshold_sweep.py --backend onnx` |
| Adversarial verifier edge-case suite | **81 / 81 passing** (20 verifier/toggle + 61 red-team edge cases) | `uv run pytest tests/unit/test_cache_verifier.py tests/unit/test_adversarial_edge_cases.py` |

Full benchmark methodology and sweep tables: [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) · Router eval: [`docs/ROUTER_EVAL.md`](docs/ROUTER_EVAL.md)

## Architecture

```mermaid
flowchart TD
    C(("API Client<br/>OpenAI SDK")) -->|POST /v1/chat/completions| GW["FastAPI Gate<br/>auth · Redis token bucket · validation"]
    C -->|GET /v1/models| CAT["ModelCatalog (TTL Cache)<br/>live provider discovery"]
    GW -->|cacheable + no bypass| EX{"L1 Exact Cache<br/>SHA-256(family+scope+prompt)<br/>Redis"}
    EX -->|hit ~1ms, $0| R["Response + x-* headers"]
    EX -->|miss| SEM["L2 Semantic Cache<br/>MiniLM ThreadPool -> FAISS + SQLite"]
    SEM --> VER{"Pluggable Verifier Toggle<br/>none · lexical · cross_encoder · onnx"}
    VER -->|allowed, $0| R
    VER -->|miss / guard_block| RT["Complexity Router<br/>Header > Model Pin > YAML Rules (0.94 F1)"]
    RT --> REL["Reliability Layer<br/>BreakerBoard · TimeoutBudget · Retries"]
    REL --> P["Provider Adapters<br/>OpenAI · Anthropic · Gemini · Groq · Local · Mock"]
    CAT --> P
    P --> NZ["Normalizer -> OpenAI Schema"]
    NZ --> R
    NZ -.->|write-through| EX
    NZ -.->|write-through| SEM
    NZ --> OBS["Observability<br/>JSON Logs · Prometheus · SQLite/Postgres"]
```

Full project flowchart & 10-minute reading guide: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) · Design spec: [`docs/DESIGN.md`](docs/DESIGN.md) · ADRs: [`docs/adr/`](docs/adr/) · Coding-agent roadmap: [`docs/CODING_AGENT_INTEGRATION.md`](docs/CODING_AGENT_INTEGRATION.md) · Video brief: [`docs/NOTEBOOKLM_VIDEO_BRIEF.md`](docs/NOTEBOOKLM_VIDEO_BRIEF.md)

## Quickstart

```bash
git clone https://github.com/ishantk2507/llm-gateway
cd llm-gateway
cp .env.example .env

# Install dependencies (add --extra onnx if using the ONNX L2 verifier):
uv sync --extra onnx

# Start gateway + Redis + Postgres + Prometheus + Grafana:
docker compose up -d
```

**No API keys? It still runs.** A built-in `MockProvider` implements the same `ProviderAdapter` contract, so routing, caching, chaos failover, and dashboards work locally at zero cost.

### Toggle Semantic Cache Verifiers

Switch verifiers with one environment variable (or `create_app(verifier_backend=...)` in tests):

```bash
# Options: none | lexical | cross_encoder | onnx
GW_CACHE__VERIFIER_BACKEND=lexical uv run uvicorn llm_gateway.main:create_app --factory --reload
```

### Live Multi-Provider Model Discovery

Fetch available models directly from **Google Gemini**, **OpenAI**, **Groq**, and **Anthropic**:

```bash
# Via gateway endpoint:
curl "http://localhost:8000/v1/models?provider=gemini&chat_only=true"

# Or standalone CLI (reads GEMINI_API_KEY / OPENAI_API_KEY / GROQ_API_KEY / ANTHROPIC_API_KEY):
PYTHONPATH=src python3 -m llm_gateway.providers.catalog --provider all --chat-only
```

## Key Design Decisions

| # | Decision | Why | ADR |
|---|---|---|---|
| 1 | Rule-based complexity router | Explainable (`rule_fired` logged on every request), 0.940 Macro F1 | [ADR-0001](docs/adr/0001-rule-based-router-over-learned.md) |
| 2 | Two-layer cache: exact then semantic | Exact hits are ~1ms and 100% safe; semantic handles paraphrases | [ADR-0002](docs/adr/0002-two-layer-cache-exact-then-semantic.md) |
| 3 | Single-turn, low-temperature caching only | Multi-turn follow-ups and high-temp prompts are unsafe to cache | [ADR-0003](docs/adr/0003-single-turn-caching-only.md) |
| 4 | Fail loud when all providers are down | Visible 503 beats silently serving stale/wrong cached responses | [ADR-0004](docs/adr/0004-fail-loud-over-degraded-cache-serving.md) |
| 5 | FAISS `IndexIDMap2(IndexFlatIP)` + SQLite | Exact IP search with deletion & TTL; single-worker locked coherency | [ADR-0005](docs/adr/0005-faiss-flat-with-documented-upgrade-path.md) |
| 6 | First-class `MockProvider` | Deterministic offline tests, chaos drills, zero-cost local boot | [ADR-0006](docs/adr/0006-mock-provider-as-first-class-citizen.md) |
| 7 | Equivalence-aware L1/L2 cache verification | Separates retrieval (cosine) from correctness (lexical + neural guards) | [ADR-0007](docs/adr/0007-equivalence-aware-semantic-cache-verification.md) |
| 8 | Dynamic provider model catalog | Live `list_models()` discovery across Gemini, OpenAI, Groq, Anthropic | [ADR-0008](docs/adr/0008-dynamic-model-catalog.md) |

## Testing & Evaluation

```bash
uv run pytest                                                         # full unit + contract + integration + chaos suite
uv run python evals/run_router_eval.py                                # 1,154-prompt router eval -> docs/ROUTER_EVAL.md
uv run python benchmarks/threshold_sweep.py --backend all             # 101-pair cache sweep -> benchmarks/results/
```

## Repository Map

```text
llm-gateway/
├── README.md
├── LICENSE                              # MIT
├── CHANGELOG.md
├── docker-compose.yml                   # gateway + redis + postgres + prometheus + grafana
├── Dockerfile
├── pyproject.toml                       # core deps + optional [onnx] extra
├── src/llm_gateway/
│   ├── main.py                          # app factory, lifespan, verifier_backend toggle
│   ├── config.py                        # env-driven pydantic-settings
│   ├── api/                             # routes_chat.py · routes_admin.py (/v1/models, /v1/health) · dependencies.py
│   ├── cache/
│   │   ├── service.py                   # exact -> semantic orchestration (system-prompt scoped)
│   │   ├── exact.py                     # SHA-256 -> Redis
│   │   ├── semantic.py                  # thread-safe FAISS + SQLite + atomic persistence
│   │   ├── embedder.py                  # MiniLM in ThreadPoolExecutor
│   │   ├── policy.py                    # cacheability, system/param scope, model_family
│   │   └── verifiers/                   # base · lexical (+ _rules/_extract) · cross_encoder · onnx · hybrid
│   ├── router/                          # classifier.py · features.py · mapping.py
│   ├── providers/                       # base · catalog · openai · anthropic · gemini · groq · local · mock · normalizer
│   ├── reliability/                     # circuit_breaker · retry · fallback · rate_limiter
│   ├── observability/                   # logging · metrics · pricing · repository
│   └── schemas/                         # openai_api · errors
├── evals/
│   ├── golden_set.jsonl                 # 1,154 labeled router prompts
│   ├── cache_golden_set.jsonl           # 101 labeled semantic-cache pairs (61 adversarial + 40 paraphrases)
│   ├── labeling_rubric.md
│   └── run_router_eval.py
├── benchmarks/
│   ├── threshold_sweep.py               # multi-backend sweep (Precision, Recall, F0.5, Macro F1, FPR, Latency)
│   └── results/                         # committed sweep outputs
├── tests/                               # unit (incl. 61 adversarial edge cases) · contract · integration · chaos
├── dashboards/                          # auto-provisioned Grafana dashboard
├── scripts/                             # smoke_test.py · agent_smoke_test.py
└── docs/                                # ARCHITECTURE · DESIGN · CODING_AGENT_INTEGRATION · NOTEBOOKLM_VIDEO_BRIEF · BENCHMARKS · ROUTER_EVAL · RUNBOOK · adr/
```

## Roadmap

- [x] Phase 0 — OpenAI-compatible proxy + `MockProvider`
- [x] Phase 1 — OpenAI & Anthropic adapters + fallback chain + normalizer
- [x] Phase 2 — Two-layer exact + semantic cache
- [x] Phase 3 — Rule-based complexity router + 1,154-prompt golden eval (0.940 Macro F1)
- [x] Phase 4 — Observability pipeline (Prometheus, SQLAlchemy, Grafana) + Gemini & Groq adapters
- [x] Phase 5 — Circuit breakers, API auth, Redis token-bucket rate limiting, chaos tests
- [x] Phase 6a — Modular L1/L2 semantic cache verifiers (lexical, PyTorch Cross-Encoder, ONNX), 61 adversarial edge-case fixes, 101-pair golden sweep, live multi-provider `/v1/models` discovery
- [ ] Phase 6b — Streaming passthrough, tool-call passthrough, BYOK per-request provider keys & live pricing catalog
