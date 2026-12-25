# Future Scope: Making LLM Gateway Plug-and-Play for Coding Agents

> **Status:** Architecture & UX Design Proposal (Target: Phases 6b – 8)
> **Goal:** Let any developer point **Hermes**, **Claude Code**, **OpenCode**, **Codex CLI**, **Aider**, **Cline**, **Cursor**, or custom MCP/LangGraph agents at `llm-gateway` in under 60 seconds — gaining unified provider fallback, live model discovery, runaway-loop cost caps, and zero-leakage caching without editing agent code.

---

## 1. Why Coding Agents Need a Different Gateway Contract

Single-shot chat apps send one user prompt and read one JSON completion. **Coding agents behave completely differently:**

| Dimension | Single-Shot Chat (v0.6.0 Today) | Autonomous Coding Agents (Hermes, Claude Code, Aider, Cline) |
|---|---|---|
| **Transport** | Synchronous JSON (`stream=false`) | **SSE Streaming (`stream=true`)** required for responsive terminals and UIs |
| **Action Interface** | Plain assistant text | **Tool / Function Calling** (`tools`, `tool_choice`, `tool_calls`, `tool` role messages) |
| **Wire Dialects** | OpenAI `/v1/chat/completions` | Both **OpenAI** (`/v1/chat/completions`, `/v1/responses`) and **Anthropic** (`/v1/messages`) |
| **Conversation Shape** | Single-turn, low-temp prompts | **20–100+ turn agentic loops** with large system prompts, repo maps, and tool outputs |
| **Caching Strategy** | Exact SHA-256 + Semantic FAISS | **Provider Prompt/Prefix Caching** for shared system+repo context; semantic cache strictly opt-in for pure read-only sub-queries |
| **Failure & Spend Risk** | Single request timeout | **Runaway retry/tool loops** burning \$5–\$20 in minutes if unchecked |
| **Key Management** | Static `.env` server keys | **BYOK headers**, local credential vault, or OAuth/subscription routing |

---

## 2. Gap Analysis Against `v0.6.0`

Today `llm-gateway` already provides the hard infrastructure foundations (provider adapters, circuit breakers, cost attribution, live `/v1/models` discovery, exact/semantic caching). Five concrete gaps separate `v0.6.0` from first-class coding-agent support:

1. **Streaming Passthrough (`stream=true`)** — `routes_chat.py` currently raises `StreamNotSupported` (`400`). Most coding agents stream by default and fail fast if SSE is rejected.
2. **Tool Calling & Structured Output Passthrough** — `ChatCompletionRequest.dropped_parameters()` currently strips `tools`, `tool_choice`, `parallel_tool_calls`, and `response_format`. Agents cannot execute shell/file tools without lossless bidirectional forwarding.
3. **Anthropic Wire Compatibility (`POST /v1/messages`)** — Tools like Claude Code speak Anthropic's Messages API natively; exposing a thin translator route lets Claude-native agents route through the same breakers, pricing table, and fallback chains as OpenAI-compatible agents like Hermes or Aider.
4. **Session-Aware Cost Caps & Loop Detection** — Current rate limiting caps RPM per API key (`TokenBucketLimiter`), not **USD spend per agent session** or **repeated identical tool-call loops**.
5. **Zero-Friction Setup UX** — Developers currently copy `.env.example`, start Docker Compose, and manually configure `OPENAI_BASE_URL`. A single CLI wizard should detect installed agents and emit working configs automatically.

---

## 3. Target User Experience ("60 Seconds to Connected")

### 3.1 One-Command Setup & Agent Connectors

Add a lightweight Typer/Click CLI entry point (`llm-gateway`) bundled in `pyproject.toml`:

```bash
# 1. Interactive setup: detects keys in env, verifies live models via ModelCatalog,
#    writes ~/.llm-gateway/config.yaml, and starts the local gateway daemon.
llm-gateway init

# 2. Generate or apply drop-in config for any coding agent:
llm-gateway connect hermes
llm-gateway connect claude-code
llm-gateway connect opencode
llm-gateway connect aider
llm-gateway connect cursor
llm-gateway connect cline

# 3. Live terminal dashboard (active sessions, spend, cache savings, circuit status):
llm-gateway top
```

### 3.2 Agent-Specific Integration Blueprints

| Coding Agent | Wire Protocol | Generated Integration Config | Gateway Superpowers Unlocked |
|---|---|---|---|
| **Hermes** | OpenAI `/v1/chat/completions` (SSE + tools) | Exports `OPENAI_BASE_URL=http://localhost:8000/v1`, `OPENAI_API_KEY=gw-local`, default `model=auto` or pinned tier (`gw/standard`, `gw/premium`) in Hermes provider profile | Auto-routes cheap repo summarization vs. premium multi-file edits; automatic Groq/Gemini/Anthropic fallback on 429s |
| **Claude Code** | Anthropic `/v1/messages` | Sets `ANTHROPIC_BASE_URL=http://localhost:8000/anthropic` + `ANTHROPIC_AUTH_TOKEN=gw-local` | Unified spend tracking, session USD cap, optional fallback to OpenAI/Gemini when Anthropic rate-limits |
| **Aider** | OpenAI `/v1/chat/completions` | Writes `~/.aider.conf.yml` pointing `openai-api-base` at `http://localhost:8000/v1` with weak/editor model split (`gw/cheap` + `gw/premium`) | Cuts Aider commit-message and repo-map costs automatically using tier routing |
| **OpenCode / Codex CLI** | OpenAI `/v1/chat/completions` & `/v1/responses` | Adds custom provider block in `~/.config/opencode/config.json` with live models synced from `GET /v1/models` | Live model picker without hardcoding model IDs |
| **Cursor / Cline / Continue** | OpenAI-compatible custom endpoint | Outputs Base URL + virtual model IDs (`gw/auto`, `gw/cheap`, `gw/premium`) + copyable API key | Full Prometheus/Grafana cost attribution per IDE session |

### 3.3 Virtual Model Aliases & Per-Request Headers

Coding agents rarely let users set custom HTTP headers on every turn, so **virtual model names** must act as first-class routing controls alongside headers:

- `model: "gw/auto"` — run the complexity router (and context-size check) per turn.
- `model: "gw/cheap"` / `"gw/standard"` / `"gw/premium"` — force a tier chain with fallback.
- `model: "gemini/gemini-2.5-pro"` or `"anthropic/claude-sonnet-4"` — pin an exact provider + model discovered from `/v1/models`.
- Optional headers for power users and SDK wrappers:
  - `x-gw-session-id: <uuid>` — groups multi-turn tool calls into one session for spend caps and loop detection.
  - `x-gw-budget-usd: 2.50` — hard cap per session; returns HTTP `402` with a clear structured message before overspending.
  - `x-gw-provider-key: <key>` — Bring Your Own Key (BYOK) override for multi-user or desktop setups (never logged, never stored in cache keys).

---

## 4. Agentic Request Lifecycle (Target Architecture)

```mermaid
sequenceDiagram
    autonumber
    participant Agent as Coding Agent (Hermes / Aider / Claude Code)
    participant GW as LLM Gateway (Stream + Tool Proxy)
    participant Guard as Session Guard (Budget + Loop Detector)
    participant Router as Context & Complexity Router
    participant Prov as Upstream Provider (Anthropic / OpenAI / Gemini / Groq)
    participant Obs as Telemetry & Session Ledger

    Agent->>GW: POST /v1/chat/completions (stream=true, tools=[...], x-gw-session-id)
    GW->>Guard: Check session USD spend & recent tool-call hash window
    alt Spend cap exceeded or 4x identical tool loop
        Guard-->>Agent: 402 / 429 Structured Actionable Error (stops runaway burn)
    else Safe to proceed
        GW->>Router: Classify turn (planning vs. edit vs. tool-result summary + token count)
        Router-->>GW: Ordered provider chain (filtered by tool_calling + context_window)
        GW->>Prov: Forward request with native prompt-caching hints & SSE stream
        loop Token & Tool-Call Delta Chunks
            Prov-->>GW: SSE chunk (text delta or tool_calls delta)
            GW-->>Agent: Forward SSE chunk (<2ms proxy overhead)
        end
        Prov-->>GW: Final usage chunk (prompt_tokens, cached_tokens, completion_tokens)
        GW->>Obs: Record exact cost (incl. cache-read discount), latency, tool count
    end
```

---

## 5. Agent-Specific Engineering Safeguards

### 5.1 Safe Caching Rules for Multi-Turn Agents
Semantic caching (`FAISS + L1/L2 verifier`) is **never** applied blindly to multi-turn coding sessions (ADR-0003 already disables caching when `len(messages) > 1`). For agents, caching splits cleanly into two safe layers:
1. **Prefix / Prompt Caching (Multi-Turn Safe):** Forward provider-native cache control breakpoints (Anthropic `cache_control: {"type": "ephemeral"}`, OpenAI/Gemini automatic prefix caching) on static system prompts, tool schemas, and repo-map prefixes — yielding 50–90% input-token cost savings with **zero risk of stale answers**.
2. **Verified Semantic Caching (Read-Only Sub-Queries Only):** Keep `llm-gateway`'s verified exact + semantic cache active for stateless helper calls agents make frequently (e.g., `"what does HTTP 429 mean"`, documentation lookups, single-turn linting/explanation helpers) where `tools` is empty and `len(messages) == 1`.

### 5.2 Capability-Aware Routing
A coding agent turn requesting `tools=[...]` with a 95k-token diff must never be routed to a provider that lacks tool calling or has a 32k context window:
- Extend `DiscoveredModel` (`providers/base.py`) with `supports_tools: bool`, `supports_streaming: bool`, and `supports_prompt_caching: bool`.
- `RouterService.chain_for(...)` filters the resolved tier chain against the request's required capabilities before `execute_with_fallback()` runs.

### 5.3 Runaway Tool-Loop Protection
Agents occasionally get stuck calling the exact same failing command (`run_tests` -> error -> identical edit -> `run_tests`).
- Track a sliding ring buffer of the last `N=6` `(tool_name, normalized_args_hash)` tuples per `x-gw-session-id` in Redis.
- If the same tool invocation repeats `>= 4` times consecutively with non-decreasing token count, interrupt with a structured `429 tool_loop_detected` error (or inject a configurable warning header) so the developer doesn't wake up to a drained API balance.

### 5.4 Live Pricing Sync & Local Account Auth (BYOK)
- **Pricing:** Merge `config/pricing.yaml` with optional periodic sync from open community pricing catalogs (e.g. LiteLLM / OpenRouter pricing JSON) so newly discovered models from `/v1/models` are priced automatically instead of flagged `priced=False`.
- **Credential Vault:** Store developer provider keys in OS keychain (`keyring`) or encrypted `~/.llm-gateway/credentials.enc` via `llm-gateway auth add gemini|openai|anthropic|groq`, eliminating plaintext `.env` files.

---

## 6. Phased Implementation Roadmap

| Phase | Scope | Concrete Acceptance Criteria |
|---|---|---|
| **Phase 6b: Streaming & Tool-Call Core** | SSE streaming passthrough (`text/event-stream`), lossless `tools`/`tool_choice`/`tool_calls` normalization across OpenAI, Anthropic, Gemini, and Groq, `gw/<tier>` virtual model aliases. | `scripts/agent_smoke_test.py` runs a real 3-turn streaming tool-call loop with zero dropped fields and accurate post-stream `usage` + `cost_usd` logging. |
| **Phase 7: Agent CLI & Dual Wire Surface** | `POST /v1/messages` Anthropic translator, `llm-gateway init` & `llm-gateway connect <agent>` CLI for Hermes, Claude Code, Aider, OpenCode, Cursor; capability-filtered routing (`supports_tools`, `input_token_limit`). | Fresh user connects Hermes or Aider in `< 60s` with zero manual JSON editing; `GET /v1/models` populates agent model dropdowns live. |
| **Phase 8: Session Guardrails & Prefix Caching** | `x-gw-session-id` spend caps, runaway tool-loop detector, provider-native prompt-cache breakpoint injection, OS-keychain BYOK store, `llm-gateway top` live TUI. | Synthetic runaway loop test trips at repeat #4 before exceeding \$0.10; Grafana dashboard tracks per-session spend and prompt-cache discount savings. |
