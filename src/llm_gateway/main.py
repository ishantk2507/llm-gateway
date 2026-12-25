"""Application factory and FastAPI lifespan wiring.

Tests inject fakes directly via keyword arguments (`providers=`, `cache=`,
`pricing=`, `repository=`, `breakers=`, `rate_limiter=`); production builds
each subsystem from `Settings` and fails loudly when required infrastructure
is unavailable.
"""

from __future__ import annotations

import sys
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI

from llm_gateway import __version__
from llm_gateway.api.routes_admin import router as admin_router
from llm_gateway.api.routes_chat import router as chat_router
from llm_gateway.cache.service import CacheService, build_cache
from llm_gateway.config import Environment, Settings, get_settings
from llm_gateway.observability.logging import (
    RequestLoggingMiddleware,
    configure_logging,
    get_logger,
)
from llm_gateway.observability.metrics import set_breaker_state
from llm_gateway.observability.pricing import PricingService
from llm_gateway.observability.repository import RequestRepository
from llm_gateway.providers.base import ProviderRegistry, build_registry
from llm_gateway.reliability.circuit_breaker import BreakerBoard
from llm_gateway.reliability.rate_limiter import TokenBucketLimiter
from llm_gateway.schemas.errors import install_exception_handlers

logger = get_logger(__name__)


async def _init_cache(
    settings: Settings,
    injected: CacheService | None,
    verifier_backend: str | None,
) -> tuple[CacheService | None, Any]:
    """Build the two-layer cache outside TEST unless an instance was injected.

    Test apps inject their own cache (fakeredis + tmp paths) so auto-building
    in TEST would demand a live Redis instance and write into the repo.
    """
    if injected is not None:
        return injected, None
    if not settings.cache.enabled or settings.app.environment == Environment.TEST:
        return None, None
    return await build_cache(settings, verifier_backend=verifier_backend)


def _init_observability(
    settings: Settings,
    pricing: PricingService | None,
    repository: RequestRepository | None,
) -> tuple[PricingService | None, RequestRepository | None]:
    """Wire pricing lookup and request-log persistence outside TEST."""
    if settings.app.environment == Environment.TEST:
        return pricing, repository
    resolved_pricing = pricing or PricingService(settings.observability.pricing_path)
    resolved_repo = repository or RequestRepository(settings.observability.database_url)
    return resolved_pricing, resolved_repo


def _init_rate_limiter(
    settings: Settings,
    injected: TokenBucketLimiter | None,
    shared_redis: Any,
) -> tuple[TokenBucketLimiter | None, Any]:
    """Attach a per-API-key token bucket when auth keys are configured.

    Reuses the cache's Redis pool when present; otherwise creates a lazy client
    so zero-infra boot still succeeds (first request logs `rate_limiter_unavailable`
    and fails open).
    """
    if injected is not None or not settings.auth.api_keys:
        return injected, None

    owned_redis = None
    if shared_redis is not None:
        client = shared_redis
    else:
        from redis import asyncio as aioredis

        client = aioredis.from_url(settings.redis.url)
        owned_redis = client

    limiter = TokenBucketLimiter(
        client, rpm=settings.auth.rate_limit_rpm, burst=settings.auth.rate_limit_burst
    )
    return limiter, owned_redis


async def _shutdown_resources(
    app: FastAPI,
    *,
    cache_redis: Any,
    limiter_redis: Any,
) -> None:
    """Close stateful resources in reverse initialization order."""
    if app.state.cache is not None:
        await app.state.cache.aclose()
    if cache_redis is not None:
        await cache_redis.aclose()
    if limiter_redis is not None:
        await limiter_redis.aclose()
    if app.state.repository is not None:
        await app.state.repository.aclose()
    await app.state.providers.close_all()


def create_app(
    settings: Settings | None = None,
    *,
    providers: ProviderRegistry | None = None,
    cache: CacheService | None = None,
    verifier_backend: str | None = None,
    pricing: PricingService | None = None,
    repository: RequestRepository | None = None,
    breakers: BreakerBoard | None = None,
    rate_limiter: TokenBucketLimiter | None = None,
) -> FastAPI:
    """Construct and wire the FastAPI gateway application."""
    settings = settings or get_settings()

    configure_logging(
        settings.app.log_level,
        pretty=settings.app.environment == Environment.DEVELOPMENT and sys.stderr.isatty(),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        from llm_gateway.providers.catalog import ModelCatalog
        from llm_gateway.router.mapping import build_router

        app.state.settings = settings
        app.state.providers = providers or build_registry(settings)
        app.state.started_at = time.monotonic()
        app.state.catalog = ModelCatalog(app.state.providers)

        app.state.router = (
            build_router(
                app.state.providers, settings.router.keywords_path, settings.router.tiers_path
            )
            if settings.router.enabled
            else None
        )

        app.state.cache, cache_redis = await _init_cache(settings, cache, verifier_backend)
        app.state.pricing, app.state.repository = _init_observability(settings, pricing, repository)

        # Breakers are pure in-memory — always on, even in TEST (tests inject
        # their own board with a fake clock when they need determinism).
        app.state.breakers = breakers or BreakerBoard(
            settings.reliability, on_state=set_breaker_state
        )
        # Prime the Prometheus gauge for every registered provider so dashboards
        # show CLOSED (0) instead of "no data" before the first failure.
        for provider in app.state.providers.all():
            set_breaker_state(provider.name, 0)

        app.state.rate_limiter, limiter_redis = _init_rate_limiter(
            settings, rate_limiter, cache_redis
        )

        active_verifier = verifier_backend or settings.cache.verifier_backend
        logger.info(
            "gateway_started",
            version=__version__,
            environment=settings.app.environment.value,
            providers=[p.name for p in app.state.providers.all()],
            cache_enabled=app.state.cache is not None,
            verifier_backend=active_verifier if settings.cache.verifier_enabled else "none",
            router_enabled=app.state.router is not None,
            observability_enabled=app.state.repository is not None,
            auth_enabled=bool(settings.auth.api_keys),
        )
        yield

        await _shutdown_resources(app, cache_redis=cache_redis, limiter_redis=limiter_redis)

    app = FastAPI(title=settings.app.app_name, version=__version__, lifespan=lifespan)
    app.add_middleware(RequestLoggingMiddleware)
    install_exception_handlers(app)
    app.include_router(chat_router)
    app.include_router(admin_router)
    return app
