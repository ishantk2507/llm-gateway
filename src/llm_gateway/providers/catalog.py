"""Provider model discovery & TTL-cached catalog (ADR-0008).

Queries ``adapter.list_models()`` across one or all registered providers and
caches results in memory so repeated ``GET /v1/models`` requests do not hit
upstream discovery endpoints on every call. Pass ``refresh=True`` to force a
live fetch.

CLI usage (fetch all live Google Gemini models directly from your terminal):
    GEMINI_API_KEY=... python3 -m llm_gateway.providers.catalog --provider gemini
    GEMINI_API_KEY=... python3 -m llm_gateway.providers.catalog --provider gemini --chat-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import time
from collections.abc import Callable
from dataclasses import asdict

from llm_gateway.providers.base import DiscoveredModel, ProviderAdapter, ProviderRegistry


class ModelCatalog:
    """In-memory TTL cache around live provider model discovery."""

    def __init__(
        self,
        registry: ProviderRegistry,
        *,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._registry = registry
        self._ttl_seconds = ttl_seconds
        self._clock = clock
        self._cache: dict[str, tuple[float, list[DiscoveredModel]]] = {}

    async def list_models(
        self,
        *,
        provider: str | None = None,
        chat_only: bool = False,
        refresh: bool = False,
    ) -> list[DiscoveredModel]:
        """Discover models for one provider (e.g. ``"gemini"``) or all registered providers."""
        adapters: list[ProviderAdapter] = (
            [self._registry.get(provider)] if provider is not None else self._registry.all()
        )
        per_provider = await asyncio.gather(
            *(self._fetch_for_adapter(adapter, refresh=refresh) for adapter in adapters)
        )
        models = [m for batch in per_provider for m in batch]
        if chat_only:
            models = [m for m in models if m.supports_chat()]
        return models

    async def _fetch_for_adapter(
        self, adapter: ProviderAdapter, *, refresh: bool
    ) -> list[DiscoveredModel]:
        now = self._clock()
        cached = self._cache.get(adapter.name)
        if not refresh and cached is not None:
            expires_at, models = cached
            if now < expires_at:
                return list(models)

        discovered = await adapter.list_models()
        self._cache[adapter.name] = (now + self._ttl_seconds, list(discovered))
        return discovered


_PROVIDER_DEFAULTS: dict[str, tuple[str, str]] = {
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com"),
    "openai": ("OPENAI_API_KEY", "https://api.openai.com/v1"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "anthropic": ("ANTHROPIC_API_KEY", "https://api.anthropic.com"),
}


def _http_get_json(url: str, headers: dict[str, str]) -> dict:
    import urllib.request

    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=20) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _fetch_provider_cli(
    provider: str, api_key: str, *, base_url: str, chat_only: bool
) -> list[dict]:
    """Standalone CLI helper using stdlib urllib (zero extra deps needed)."""
    import urllib.parse

    models: list[dict] = []
    base = base_url.rstrip("/")

    if provider == "gemini":
        from llm_gateway.providers.gemini_adapter import parse_gemini_model

        page_token: str | None = None
        for _ in range(20):
            params = {"pageSize": "100"}
            if page_token:
                params["pageToken"] = page_token
            url = f"{base}/v1beta/models?{urllib.parse.urlencode(params)}"
            payload = _http_get_json(url, {"x-goog-api-key": api_key})
            for raw in payload.get("models", []):
                parsed = parse_gemini_model(raw)
                if parsed.id and (not chat_only or parsed.supports_chat()):
                    models.append(asdict(parsed))
            page_token = payload.get("nextPageToken")
            if not page_token:
                break
        return models

    if provider in ("openai", "groq"):
        from llm_gateway.providers.openai_adapter import parse_openai_model

        payload = _http_get_json(f"{base}/models", {"Authorization": f"Bearer {api_key}"})
        for raw in payload.get("data", []):
            if raw.get("active") is False:
                continue
            parsed = parse_openai_model(raw, provider=provider)
            if parsed.id and (not chat_only or parsed.supports_chat()):
                models.append(asdict(parsed))
        return models

    if provider == "anthropic":
        from llm_gateway.providers.anthropic_adapter import parse_anthropic_model

        after_id: str | None = None
        for _ in range(20):
            params = {"limit": "100"}
            if after_id:
                params["after_id"] = after_id
            url = f"{base}/v1/models?{urllib.parse.urlencode(params)}"
            payload = _http_get_json(
                url, {"x-api-key": api_key, "anthropic-version": "2023-06-01"}
            )
            for raw in payload.get("data", []):
                parsed = parse_anthropic_model(raw)
                if parsed.id and (not chat_only or parsed.supports_chat()):
                    models.append(asdict(parsed))
            if not payload.get("has_more") or not payload.get("last_id"):
                break
            after_id = str(payload["last_id"])
        return models

    raise SystemExit(f"Unsupported provider: {provider!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch live models directly from provider APIs.")
    parser.add_argument(
        "--provider",
        choices=("gemini", "openai", "groq", "anthropic", "all"),
        default="all",
    )
    parser.add_argument("--chat-only", action="store_true", help="Only chat-capable models")
    parser.add_argument("--base-url", default=None, help="Optional base URL override (single provider)")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Print full JSON")
    args = parser.parse_args()

    targets = list(_PROVIDER_DEFAULTS) if args.provider == "all" else [args.provider]
    all_models: list[dict] = []
    for name in targets:
        env_var, default_url = _PROVIDER_DEFAULTS[name]
        api_key = os.environ.get(env_var, "").strip()
        if not api_key:
            if args.provider != "all":
                raise SystemExit(f"Set {env_var} in your environment to fetch live {name} models.")
            continue
        url = args.base_url if (args.base_url and args.provider != "all") else default_url
        batch = asyncio.run(
            _fetch_provider_cli(name, api_key, base_url=url, chat_only=args.chat_only)
        )
        all_models.extend(batch)

    if args.as_json:
        print(json.dumps(all_models, indent=2))
        return

    print(f"Found {len(all_models)} models across {args.provider}:\n")
    for m in all_models:
        in_tok = m["input_token_limit"] or "-"
        out_tok = m["output_token_limit"] or "-"
        print(
            f"  [{m['provider']:<9}] {m['id']:<38} in={str(in_tok):<10} out={str(out_tok):<8} "
            f"{m['display_name'] or ''}"
        )


if __name__ == "__main__":
    main()
