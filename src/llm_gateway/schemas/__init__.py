"""Pydantic request/response contracts and OpenAI-formatted error handlers.

- `openai_api.py`: `ChatCompletionRequest`, `ChatCompletionResponse`, and usage models.
- `errors.py`: Typed gateway exceptions (`ProviderError`, `StreamNotSupported`,
  `AllProvidersFailed`, etc.) mapped to OpenAI-compatible JSON error envelopes.
"""
