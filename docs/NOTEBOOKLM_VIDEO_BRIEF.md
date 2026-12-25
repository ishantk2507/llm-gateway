# NotebookLM Video Overview — Source Pack & Storyboard

> **How to generate the explainer video in Gemini Notebook (NotebookLM):**
> 1. Open [notebooklm.google.com](https://notebooklm.google.com) and click **Create new notebook**.
> 2. Upload **this file** (`docs/NOTEBOOKLM_VIDEO_BRIEF.md`) along with `docs/ARCHITECTURE.md` and `docs/BENCHMARKS.md` as sources.
> 3. In the **Studio** panel, click **Video Overview** -> click the **Customize** icon -> paste the prompt from **Section 2** below -> click **Generate**.

---

## 1. Project Narrative Source (Upload-Ready Knowledge Base)

### What Is LLM Gateway?
**LLM Gateway** is a production-minded, open-source Python (`FastAPI`) proxy that puts a single OpenAI-compatible endpoint (`POST /v1/chat/completions`) in front of multiple LLM providers — **OpenAI, Anthropic, Google Gemini, Groq, local Ollama models, and a deterministic MockProvider** for zero-cost offline testing.

Most teams calling LLM APIs directly hit three costly walls:
1. **Fragmented provider APIs and brittle outages** — every vendor uses different schemas, headers, and error formats, and a single rate-limit spike (`429`) breaks user requests.
2. **Naive semantic caching leaks wrong answers** — standard cosine similarity over sentence embeddings measures *topic overlap*, not *answer equivalence*. For example, with `all-MiniLM-L6-v2`, `"reverse a linked list"` and `"reverse a doubly linked list"` score **0.96 cosine similarity**, and `"how to deploy on AWS"` vs. `"how to NOT deploy on AWS"` score well above typical thresholds — causing a naive cache to return a confidently wrong answer.
3. **Zero cost or routing visibility** — sending trivial prompts to frontier models wastes budget, while spend and cache savings remain invisible.

### How the Architecture Solves All Three
Every incoming request passes through six clean, observable stages:
1. **API Gate (`api/dependencies.py`, `api/routes_chat.py`):** Validates the OpenAI schema, enforces optional API-key auth and fail-open Redis token-bucket rate limiting, and sets standard observability headers (`x-cache-hit`, `x-provider-used`, `x-routing-tier`, `x-cost-usd`).
2. **Two-Layer Verified Cache (`cache/`):**
   - **Layer 1 (Exact Match):** Computes a SHA-256 hash scoped by normalized prompt, model family, system prompt hash, and sampling parameters in Redis. Exact hits return in ~1 ms at **\$0**.
   - **Layer 2 (Semantic Cache + Pluggable Verifiers):** Embeds the prompt off the event loop (`MiniLM-L6-v2`), queries a thread-safe FAISS `IndexIDMap2(IndexFlatIP)` index paired with SQLite payload storage, and runs a **pluggable equivalence verifier** (`GW_CACHE__VERIFIER_BACKEND=none|lexical|cross_encoder|onnx`) before ever serving a hit.
3. **Deterministic Complexity Router (`router/`):** Instead of paying extra LLM latency to classify prompts, a YAML-driven feature extractor and rule engine classifies requests into `CHEAP`, `STANDARD`, or `PREMIUM` tiers in sub-millisecond time, logging `rule_fired` on every request for full explainability. On a committed **1,154-prompt golden dataset**, it achieves **0.940 Macro F1** (cheap 0.93, standard 0.93, premium 0.96).
4. **Resilience & Failover (`reliability/`):** Every upstream call executes inside a shared `TimeoutBudget` with exponential backoff + jitter and an in-memory per-provider **Circuit Breaker** (`CLOSED` -> `OPEN` -> `HALF_OPEN`). When a provider trips, the fallback walker skips it immediately and fails over to the next provider in the tier chain. If every provider is down, the gateway fails loud with `503 AllProvidersDown` rather than silently serving stale cache entries (ADR-0004).
5. **Live Multi-Provider Model Discovery (`providers/catalog.py`, `GET /v1/models`):** Dynamically fetches live model catalogs directly from Google Gemini, OpenAI, Groq, and Anthropic with TTL caching and per-provider fault isolation — eliminating stale hardcoded model lists.
6. **Single-Point Observability (`observability/`):** One FastAPI middleware emits structured JSON logs, Prometheus counters/histograms/breaker gauges, exact provider-reported token cost attribution (`config/pricing.yaml`), and async SQLAlchemy persistence (SQLite locally, PostgreSQL in Docker Compose) with auto-provisioned Grafana dashboards.

### Engineering Proof: The 101-Pair Semantic Cache Bake-Off
Rather than guessing thresholds, we built an **adversarial red-team test suite (61 edge cases)** covering negations, polarity flips, numbers and units (`10%` vs `10`, `.5` vs `5`, `10ms` vs `10s`), code operators (`<=` vs `<`), directional swaps (`encode UTF-8 to Base64` vs `Base64 to UTF-8`), non-Latin scripts, and system-prompt isolation — plus a **101-pair golden benchmark** (61 adversarial traps + 40 true paraphrases) sweeping MiniLM cosine thresholds from `0.80` to `0.97`:

- **Naive `cosine_only` at threshold 0.95:** **34.43% False Positive Rate** (21 wrong answers leaked out of 61 adversarial pairs!), 65.00% recall, 57.02% F0.5.
- **`cosine` (0.88–0.90) + L1 Deterministic Lexical Verifier:** **0.00% False Positive Rate (0 wrong hits)**, **87.50% recall**, **97.22% F0.5**, **94.70% Macro F1**, adding just **0.112 ms** average verification latency.
- **`cosine` + L2 PyTorch Cross-Encoder (`quora-distilroberta-base`):** 6.56% FPR, 72.50% recall, 84.30% F0.5 at 65.09 ms.
- **`cosine` + L2 ONNX Runtime Cross-Encoder (`albert-duplicate-onnx`):** 8.20% FPR, **90.00% recall** (highest paraphrase recovery via near-miss promotion), 88.24% F0.5 at **46.89 ms** (~1.4x faster than PyTorch).

**Key engineering insight:** Separating retrieval (bi-encoder cosine) from equivalence verification (precision-weighted L1 rules + optional L2 neural promotion) cut false positives from **34.4% down to 0.0%** while *increasing* paraphrase recall from **65.0% to 87.5%** — at 1/500th the latency of a neural reranker.

### What's Next: Plug-and-Play for Coding Agents
The next roadmap milestone (`docs/CODING_AGENT_INTEGRATION.md`) turns `llm-gateway` into a drop-in proxy for autonomous coding agents like **Hermes, Claude Code, Aider, OpenCode, and Cursor** by adding SSE streaming passthrough, tool-calling normalization, an Anthropic `/v1/messages` translator, per-session USD spend caps, runaway tool-loop detection, and a one-command `llm-gateway connect <agent>` CLI.

---

## 2. Copy-Paste Prompt for NotebookLM Video Overview

Paste this into NotebookLM's **Video Overview -> Customize** box:

> Create a crisp, technical 4–5 minute engineering explainer video about **LLM Gateway** aimed at software engineers, AI/ML engineers, and technical recruiters.
>
> **Tone:** Clear, confident, grounded in real numbers — no generic AI hype.
>
> **Structure to follow:**
> 1. **The Hook (30s):** Show the real problem with naive LLM proxies — why cosine similarity alone leaks wrong cached answers (use the concrete example: `"reverse a linked list"` vs. `"reverse a doubly linked list"` scoring 0.96 cosine, leading to a **34.43% false positive rate** at 0.95).
> 2. **Architecture Walkthrough (75s):** Trace a single request through the 6-stage pipeline: FastAPI gate -> Exact Redis cache (~1ms, \$0) -> Semantic FAISS cache + pluggable L1/L2 verifier -> Deterministic YAML complexity router (0.940 Macro F1 across 1,154 prompts) -> Circuit breakers & budgeted fallback -> Unified multi-provider adapters + live `/v1/models` discovery + Prometheus/Grafana observability.
> 3. **The Benchmark Reveal (75s):** Contrast the 4 cache verification strategies on the 101-pair adversarial benchmark — highlight how the 0.11 ms deterministic L1 lexical verifier drops false positives from **34.43% to 0.00%** while lifting recall from **65.0% to 87.5%** (97.22% F0.5), and explain the tradeoff vs. the PyTorch Cross-Encoder (65 ms) and ONNX Runtime Cross-Encoder (47 ms, 90% recall).
> 4. **Hardening & Adversarial Testing (45s):** Highlight the 61 red-team edge cases (negations, units, operators, directional swaps, system-prompt isolation) and why zero-cost `MockProvider` testing makes the whole stack reproducible locally.
> 5. **Future Scope — Coding Agents (35s):** Close with the vision for connecting coding agents like Hermes, Claude Code, and Aider in one command (`llm-gateway connect`), adding SSE streaming, tool-call passthrough, prefix caching, and runaway-loop spend caps.

---

## 3. Scene-by-Scene Visual Storyboard (Reference)

| Scene | Duration | Visual Focus | Key On-Screen Metric / Takeaway |
|---|---|---|---|
| **1. The Silent Bug** | 0:00 – 0:35 | Side-by-side prompt pair (`linked list` vs. `doubly linked list`, `0.96 cosine`) returning a wrong cached answer | **34.43% FPR** with naive cosine @ 0.95 |
| **2. End-to-End Pipeline** | 0:35 – 1:45 | Animated walkthrough of the full Mermaid architecture (`docs/ARCHITECTURE.md`) from Client -> Cache -> Router -> Breakers -> Providers | 1 endpoint · 6 providers · `$0` cache fast-path |
| **3. Two-Stage Verification** | 1:45 – 2:55 | Decision tree showing Exact SHA-256 -> FAISS Top-K -> L1 Lexical Guard (`0.11ms`) -> Optional L2 ONNX/Cross-Encoder | **0.00% FPR · 87.5% Recall · 97.22% F0.5** |
| **4. Router & Resilience** | 2:55 – 3:45 | Complexity tiers (`CHEAP` / `STANDARD` / `PREMIUM`) + Circuit Breaker state diagram (`CLOSED` -> `OPEN` -> `HALF_OPEN`) + live `/v1/models` | **0.940 Macro F1** (1,154 prompts) · Fail-loud 503 |
| **5. Red-Team Hardening** | 3:45 – 4:20 | Rapid showcase of caught traps: `10%` vs `10`, `<=` vs `<`, `UTF-8 -> Base64` swap, system-prompt leak | **81 / 81** verifier + adversarial tests passing |
| **6. Coding-Agent Future** | 4:20 – 5:00 | `llm-gateway connect hermes` terminal mockup + streaming tool-loop with USD budget guard | Ready for Hermes, Claude Code, Aider, Cursor |
