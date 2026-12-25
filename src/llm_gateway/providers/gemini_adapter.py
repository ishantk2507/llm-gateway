"""Gemini adapter — transport only; all translation lives in normalizer.py.

One attempt, like every adapter (retry/fallback live above). The dialect
quirk this adapter owns: the model lives in the URL path, not the body —
so virtual-model substitution happens here, at URL-build time."""

from __future__ import annotations

import httpx

from llm_gateway.config import GeminiProviderSettings
from llm_gateway.providers.base import DiscoveredModel, ProviderAdapter
from llm_gateway.providers.normalizer import (
    build_gemini_body,
    classify_provider_error,
    parse_gemini_response,
)
from llm_gateway.schemas.errors import ProviderFailure
from llm_gateway.schemas.openai_api import (
    VIRTUAL_MODELS,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

_API_VERSION = "v1beta"
_MAX_DISCOVERY_PAGES = 20


def parse_gemini_model(raw: dict) -> DiscoveredModel:
    """Convert one item from Google's ``GET /v1beta/models`` payload into a DiscoveredModel."""
    raw_name = str(raw.get("name", ""))
    model_id = raw_name.removeprefix("models/")
    methods = tuple(str(m) for m in (raw.get("supportedGenerationMethods") or ()))
    return DiscoveredModel(
        id=model_id,
        provider="gemini",
        display_name=raw.get("displayName"),
        description=raw.get("description"),
        input_token_limit=raw.get("inputTokenLimit"),
        output_token_limit=raw.get("outputTokenLimit"),
        supported_methods=methods,
        raw_name=raw_name or None,
    )


class GeminiAdapter(ProviderAdapter):
    name = "gemini"

    def __init__(
        self,
        settings: GeminiProviderSettings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(
            base_url=settings.base_url,
            headers={"x-goog-api-key": settings.api_key.get_secret_value()},
            timeout=settings.timeout_s,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        serving_model = self._settings.model if request.model in VIRTUAL_MODELS else request.model
        body = build_gemini_body(request)
        url = f"/{_API_VERSION}/models/{serving_model}:generateContent"
        try:
            response = await self._client.post(url, json=body)
        except httpx.HTTPError as exc:
            raise ProviderFailure(f"{self.name}: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 200:
            classify_provider_error(
                status_code=response.status_code, provider=self.name, body=response.text
            )
        return parse_gemini_response(response.json(), serving_model)

    async def list_models(
        self,
        *,
        only_generate_content: bool = False,
        page_size: int = 100,
    ) -> list[DiscoveredModel]:
        """Fetch all available models from Google's ``GET /v1beta/models`` API.

        Follows ``nextPageToken`` automatically until exhausted (capped at
        ``_MAX_DISCOVERY_PAGES`` to guard against malformed pagination loops).
        """
        models: list[DiscoveredModel] = []
        page_token: str | None = None

        for _ in range(_MAX_DISCOVERY_PAGES):
            params: dict[str, str | int] = {"pageSize": page_size}
            if page_token:
                params["pageToken"] = page_token
            try:
                response = await self._client.get(f"/{_API_VERSION}/models", params=params)
            except httpx.HTTPError as exc:
                raise ProviderFailure(f"{self.name}: {type(exc).__name__}: {exc}") from exc
            if response.status_code != 200:
                classify_provider_error(
                    status_code=response.status_code, provider=self.name, body=response.text
                )
            payload = response.json()
            for raw in payload.get("models", []):
                parsed = parse_gemini_model(raw)
                if not parsed.id:
                    continue
                if only_generate_content and not parsed.supports_chat():
                    continue
                models.append(parsed)

            page_token = payload.get("nextPageToken")
            if not page_token:
                break

        return models

    async def health_check(self) -> bool:
        """GET /v1beta/models — one round trip that genuinely answers
        'key valid + reachable'."""
        try:
            response = await self._client.get(f"/{_API_VERSION}/models")
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def aclose(self) -> None:
        await self._client.aclose()
