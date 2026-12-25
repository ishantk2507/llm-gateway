"""Anthropic adapter — transport only. The three dialect differences (auth
headers, /v1/messages, system-as-top-level-field) all live in the normalizer;
this file just carries bytes."""

from __future__ import annotations

import httpx

from llm_gateway.config import AnthropicProviderSettings
from llm_gateway.providers.base import DiscoveredModel, ProviderAdapter
from llm_gateway.providers.normalizer import (
    build_anthropic_body,
    classify_provider_error,
    parse_anthropic_response,
)
from llm_gateway.schemas.errors import ProviderFailure
from llm_gateway.schemas.openai_api import (
    VIRTUAL_MODELS,
    ChatCompletionRequest,
    ChatCompletionResponse,
)

_MAX_DISCOVERY_PAGES = 20


def parse_anthropic_model(raw: dict) -> DiscoveredModel:
    """Convert one item from Anthropic's ``GET /v1/models`` payload into a DiscoveredModel."""
    model_id = str(raw.get("id", ""))
    return DiscoveredModel(
        id=model_id,
        provider="anthropic",
        display_name=raw.get("display_name") or model_id or None,
        description=raw.get("created_at"),
        supported_methods=("generateContent",),
        raw_name=model_id or None,
    )


class AnthropicAdapter(ProviderAdapter):
    name = "anthropic"

    def __init__(
        self,
        settings: AnthropicProviderSettings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings
        self._client = client or httpx.AsyncClient(
            base_url=settings.base_url,
            headers={
                "x-api-key": settings.api_key.get_secret_value(),
                "anthropic-version": "2023-06-01",
            },
            timeout=settings.timeout_s,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        serving_model = self._settings.model if request.model in VIRTUAL_MODELS else request.model
        body = build_anthropic_body(request, serving_model)
        try:
            response = await self._client.post("/v1/messages", json=body)
        except httpx.HTTPError as exc:
            raise ProviderFailure(f"anthropic: {type(exc).__name__}: {exc}") from exc
        if response.status_code != 200:
            classify_provider_error(
                status_code=response.status_code, provider="anthropic", body=response.text
            )
        return parse_anthropic_response(response.json(), serving_model)

    async def list_models(self, *, limit: int = 100) -> list[DiscoveredModel]:
        """Fetch all available Claude models from Anthropic's ``GET /v1/models`` API.

        Follows cursor pagination via ``has_more`` + ``last_id`` -> ``after_id``.
        """
        models: list[DiscoveredModel] = []
        after_id: str | None = None

        for _ in range(_MAX_DISCOVERY_PAGES):
            params: dict[str, str | int] = {"limit": limit}
            if after_id:
                params["after_id"] = after_id
            try:
                response = await self._client.get("/v1/models", params=params)
            except httpx.HTTPError as exc:
                raise ProviderFailure(f"{self.name}: {type(exc).__name__}: {exc}") from exc
            if response.status_code != 200:
                classify_provider_error(
                    status_code=response.status_code, provider=self.name, body=response.text
                )
            payload = response.json()
            for raw in payload.get("data", []):
                parsed = parse_anthropic_model(raw)
                if parsed.id:
                    models.append(parsed)

            if not payload.get("has_more") or not payload.get("last_id"):
                break
            after_id = str(payload["last_id"])

        return models

    async def health_check(self) -> bool:
        try:
            response = await self._client.get("/v1/models")
        except httpx.HTTPError:
            return False
        return response.status_code == 200

    async def aclose(self) -> None:
        await self._client.aclose()
