"""HTTP API surface for llm-gateway.

- `routes_chat.py`: OpenAI-compatible `POST /v1/chat/completions` pipeline.
- `routes_admin.py`: Health, Prometheus `/metrics`, live `/v1/models`, cost
  analytics, cache invalidation, and provider chaos controls.
- `dependencies.py`: Optional API-key auth and per-key Redis token-bucket gate.
"""
