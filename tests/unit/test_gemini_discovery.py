"""Unit tests for Google Gemini live model discovery and ModelCatalog caching."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass

import pytest

from llm_gateway.providers.base import DiscoveredModel, ProviderAdapter, ProviderRegistry
from llm_gateway.providers.catalog import ModelCatalog
from llm_gateway.providers.gemini_adapter import GeminiAdapter, parse_gemini_model


@dataclass
class _FakeResponse:
    status_code: int
    payload: dict
    text: str = ""

    def json(self) -> dict:
        return self.payload


class _FakeGeminiClient:
    def __init__(self, pages: dict[str | None, _FakeResponse]) -> None:
        self._pages = pages
        self.calls: list[tuple[str, dict]] = []

    async def get(self, url: str, *, params: dict | None = None) -> _FakeResponse:
        params = params or {}
        self.calls.append((url, dict(params)))
        token = params.get("pageToken")
        return self._pages[token]

    async def aclose(self) -> None:
        pass


class _StubSettings:
    base_url = "https://generativelanguage.googleapis.com"
    model = "gemini-2.5-flash"
    timeout_s = 10.0


def test_parse_gemini_model_strips_prefix_and_extracts_limits():
    raw = {
        "name": "models/gemini-2.5-flash",
        "displayName": "Gemini 2.5 Flash",
        "description": "Fast multimodal model",
        "inputTokenLimit": 1048576,
        "outputTokenLimit": 65536,
        "supportedGenerationMethods": ["generateContent", "countTokens"],
    }
    m = parse_gemini_model(raw)
    assert m.id == "gemini-2.5-flash"
    assert m.provider == "gemini"
    assert m.raw_name == "models/gemini-2.5-flash"
    assert m.input_token_limit == 1048576
    assert m.output_token_limit == 65536
    assert m.supports_chat()


def test_gemini_list_models_follows_pagination_and_filters_chat_only():
    pages = {
        None: _FakeResponse(
            200,
            {
                "models": [
                    {
                        "name": "models/gemini-2.5-pro",
                        "displayName": "Gemini 2.5 Pro",
                        "supportedGenerationMethods": ["generateContent"],
                    },
                    {
                        "name": "models/text-embedding-004",
                        "displayName": "Text Embedding 004",
                        "supportedGenerationMethods": ["embedContent"],
                    },
                ],
                "nextPageToken": "page-2",
            },
        ),
        "page-2": _FakeResponse(
            200,
            {
                "models": [
                    {
                        "name": "models/gemini-2.5-flash",
                        "displayName": "Gemini 2.5 Flash",
                        "supportedGenerationMethods": ["generateContent", "countTokens"],
                    }
                ]
            },
        ),
    }
    client = _FakeGeminiClient(pages)
    adapter = GeminiAdapter(_StubSettings(), client=client)  # type: ignore[arg-type]

    all_models = asyncio.run(adapter.list_models())
    assert [m.id for m in all_models] == [
        "gemini-2.5-pro",
        "text-embedding-004",
        "gemini-2.5-flash",
    ]
    assert len(client.calls) == 2
    assert client.calls[0] == ("/v1beta/models", {"pageSize": 100})
    assert client.calls[1] == ("/v1beta/models", {"pageSize": 100, "pageToken": "page-2"})

    chat_models = asyncio.run(adapter.list_models(only_generate_content=True))
    assert [m.id for m in chat_models] == ["gemini-2.5-pro", "gemini-2.5-flash"]


class _CountingAdapter(ProviderAdapter):
    def __init__(self, name: str, models: list[DiscoveredModel]) -> None:
        self.name = name
        self._models = models
        self.calls = 0

    async def complete(self, request):  # pragma: no cover
        raise NotImplementedError

    async def health_check(self) -> bool:
        return True

    async def list_models(self) -> list[DiscoveredModel]:
        self.calls += 1
        return list(self._models)


def test_model_catalog_caches_with_ttl_and_supports_refresh():
    now = 100.0

    def fake_clock() -> float:
        return now

    gemini = _CountingAdapter(
        "gemini",
        [
            DiscoveredModel(
                id="gemini-2.5-flash",
                provider="gemini",
                supported_methods=("generateContent",),
            ),
            DiscoveredModel(
                id="text-embedding-004",
                provider="gemini",
                supported_methods=("embedContent",),
            ),
        ],
    )
    registry = ProviderRegistry()
    registry.register(gemini)
    catalog = ModelCatalog(registry, ttl_seconds=60.0, clock=fake_clock)

    first = asyncio.run(catalog.list_models(provider="gemini"))
    second = asyncio.run(catalog.list_models(provider="gemini", chat_only=True))
    assert len(first) == 2
    assert [m.id for m in second] == ["gemini-2.5-flash"]
    assert gemini.calls == 1  # served from TTL cache

    # Force live refresh
    asyncio.run(catalog.list_models(provider="gemini", refresh=True))
    assert gemini.calls == 2

    # Expire TTL
    now += 61.0
    asyncio.run(catalog.list_models(provider="gemini"))
    assert gemini.calls == 3


def test_model_catalog_unknown_provider_raises_lookup_error():
    catalog = ModelCatalog(ProviderRegistry())
    with pytest.raises(LookupError):
        asyncio.run(catalog.list_models(provider="gemini"))


def test_openai_and_groq_list_models_tag_provider_and_skip_inactive():
    from pydantic import SecretStr

    from llm_gateway.config import GroqProviderSettings, OpenAIProviderSettings
    from llm_gateway.providers.groq_adapter import GroqAdapter
    from llm_gateway.providers.openai_adapter import OpenAIAdapter

    class _SimpleClient:
        def __init__(self, payload: dict) -> None:
            self._payload = payload

        async def get(self, url: str, *, params: dict | None = None) -> _FakeResponse:
            assert url == "/models"
            return _FakeResponse(200, self._payload)

        async def aclose(self) -> None:
            pass

    openai_client = _SimpleClient(
        {
            "data": [
                {"id": "gpt-4o", "owned_by": "openai"},
                {"id": "text-embedding-3-small", "owned_by": "openai"},
            ]
        }
    )
    oa = OpenAIAdapter(
        OpenAIProviderSettings(api_key=SecretStr("sk-test")),
        client=openai_client,  # type: ignore[arg-type]
    )
    oa_models = asyncio.run(oa.list_models())
    assert [(m.id, m.provider, m.supports_chat()) for m in oa_models] == [
        ("gpt-4o", "openai", True),
        ("text-embedding-3-small", "openai", False),
    ]

    groq_client = _SimpleClient(
        {
            "data": [
                {
                    "id": "llama-3.3-70b-versatile",
                    "owned_by": "Meta",
                    "context_window": 131072,
                    "max_completion_tokens": 32768,
                    "active": True,
                },
                {"id": "legacy-model", "owned_by": "Meta", "active": False},
            ]
        }
    )
    groq = GroqAdapter(
        GroqProviderSettings(api_key=SecretStr("gsk-test")),
        client=groq_client,  # type: ignore[arg-type]
    )
    groq_models = asyncio.run(groq.list_models())
    assert len(groq_models) == 1
    assert groq_models[0].id == "llama-3.3-70b-versatile"
    assert groq_models[0].provider == "groq"
    assert groq_models[0].input_token_limit == 131072
    assert groq_models[0].output_token_limit == 32768


def test_anthropic_list_models_follows_after_id_cursor():
    from pydantic import SecretStr

    from llm_gateway.config import AnthropicProviderSettings
    from llm_gateway.providers.anthropic_adapter import AnthropicAdapter

    class _PagedAnthropicClient:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict]] = []

        async def get(self, url: str, *, params: dict | None = None) -> _FakeResponse:
            params = params or {}
            self.calls.append((url, dict(params)))
            if "after_id" not in params:
                return _FakeResponse(
                    200,
                    {
                        "data": [
                            {
                                "id": "claude-sonnet-4-20250514",
                                "display_name": "Claude Sonnet 4",
                                "created_at": "2025-05-14T00:00:00Z",
                            }
                        ],
                        "has_more": True,
                        "last_id": "claude-sonnet-4-20250514",
                    },
                )
            return _FakeResponse(
                200,
                {
                    "data": [
                        {
                            "id": "claude-3-5-haiku-latest",
                            "display_name": "Claude 3.5 Haiku",
                            "created_at": "2024-10-22T00:00:00Z",
                        }
                    ],
                    "has_more": False,
                    "last_id": "claude-3-5-haiku-latest",
                },
            )

        async def aclose(self) -> None:
            pass

    client = _PagedAnthropicClient()
    anth = AnthropicAdapter(
        AnthropicProviderSettings(api_key=SecretStr("sk-ant-test")),
        client=client,  # type: ignore[arg-type]
    )
    models = asyncio.run(anth.list_models())
    assert [(m.id, m.provider) for m in models] == [
        ("claude-sonnet-4-20250514", "anthropic"),
        ("claude-3-5-haiku-latest", "anthropic"),
    ]
    assert client.calls == [
        ("/v1/models", {"limit": 100}),
        ("/v1/models", {"limit": 100, "after_id": "claude-sonnet-4-20250514"}),
    ]
