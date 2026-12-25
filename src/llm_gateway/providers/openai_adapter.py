"""OpenAI adapter — transport only; all translation lives in normalizer.py.

Makes exactly ONE attempt. Retrying and falling back are layers above
(reliability/), which is what keeps this contract-testable.
"""

from __future__ import annotations

import httpx

from llm_gateway.config import OpenAIProviderSettings
from llm_gateway.providers.base import DiscoveredModel, ProviderAdapter
from llm_gateway.providers.normalizer import (
    build_openai_body,
    classify_provider_error,
    parse_openai_response,
)
from llm_gateway.schemas.errors import ProviderFailure
from llm_gateway.schemas.openai_api import (
    VIRTUAL_MODELS,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

# Non-chat model ID prefixes to exclude when chat_only=True is requested.
_NON_CHAT_PREFIXES = (
    "text-embedding-",
    "embedding-",
    "whisper-",
    "tts-",
    "dall-e-",
    "omni-moderation-",
    "text-moderation-",
    "babbage-",
    "davinci-",
    "playai-tts",
)


def parse_openai_model(raw: dict, *, provider: str) -> DiscoveredModel:
    """Convert one item from an OpenAI-compatible ``GET /models`` payload (OpenAI, Groq, Ollama)."""
    model_id = str(raw.get("id", ""))
    lower_id = model_id.lower()
    is_non_chat = lower_id.startswith(_NON_CHAT_PREFIXES) or "embedding" in lower_id
    methods: tuple[str, ...] = ("embedContent",) if is_non_chat else ("generateContent",)
    return DiscoveredModel(
        id=model_id,
        provider=provider,
        display_name=raw.get("display_name") or model_id or None,
        description=raw.get("owned_by"),
        input_token_limit=raw.get("context_window"),
        output_token_limit=raw.get("max_completion_tokens"),
        supported_methods=methods,
        raw_name=model_id or None,
    )


class OpenAIAdapter(ProviderAdapter):
    name = "openai"

    def __init__(
        self,
        settings: OpenAIProviderSettings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        # One client for the adapter's lifetime (connection reuse). Its
        # timeout is a lower bound of defense — retry.py's wait_for slices
        # the real budget above it.
        self._client = client or httpx.AsyncClient(
            base_url=settings.base_url,
            headers={"Authorization": f"Bearer {settings.api_key.get_secret_value()}"},
            timeout=settings.timeout_s,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        serving_model = self._settings.model if request.model in VIRTUAL_MODELS else request.model
        body = build_openai_body(request, serving_model)
        try:
            response = await self._client.post("/chat/completions", json=body)
        except httpx.HTTPError as exc:
            raise ProviderFailure(f"{self.name}: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 200:
            classify_provider_error(
                status_code=response.status_code, provider=self.name, body=response.text
            )
        return parse_openai_response(response.json())

    async def list_models(self) -> list[DiscoveredModel]:
        """Fetch live models from ``GET /models`` (works for both OpenAI and Groq)."""
        try:
            response = await self._client.get("/models")
        except httpx.HTTPError as exc:
            raise ProviderFailure(f"{self.name}: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 200:
            classify_provider_error(
                status_code=response.status_code, provider=self.name, body=response.text
            )
        payload = response.json()
        models: list[DiscoveredModel] = []
        for raw in payload.get("data", []):
            # Groq returns active=False for deprecated models; skip inactive entries.
            if raw.get("active") is False:
                continue
            parsed = parse_openai_model(raw, provider=self.name)
            if parsed.id:
                models.append(parsed)
        return models

    async def health_check(self) -> bool:
        """One cheap round trip that genuinely answers 'key valid + reachable'."""
        try:
            response = await self._client.get("/models")
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def aclose(self) -> None:
        await self._client.aclose()
