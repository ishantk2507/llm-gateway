"""LLM provider adapters, response normalization, and live model discovery.

- `base.py`: `ProviderAdapter` protocol, `DiscoveredModel`, and `ProviderRegistry`.
- `normalizer.py`: Shared OpenAI-compatible wire normalization helpers.
- `catalog.py`: TTL-cached multi-provider `/v1/models` aggregator + CLI.
- `openai_adapter.py`, `anthropic_adapter.py`, `gemini_adapter.py`,
  `groq_adapter.py`, `local_adapter.py`, `mock_adapter.py`: Vendor adapters.
"""
