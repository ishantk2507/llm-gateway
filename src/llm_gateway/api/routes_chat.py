"""POST /v1/chat/completions — end-to-end request lifecycle (DESIGN.md §6).

Pipeline stages in execution order:
1. Validate payload, reject unsupported `stream=true`, warn on dropped fields.
2. Cache lookup (exact SHA-256 -> semantic FAISS + verifier); hits return at $0.
3. Complexity routing (header pin > model pin > YAML rule classifier).
4. Budgeted provider execution with retries, circuit breakers, and fallback.
5. Write-through cache store on success.
6. Cost attribution from published rates x provider-reported usage + headers.

The request middleware reads bound structlog fields to record Prometheus
metrics and persist request logs in one central observation point.
"""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, Request, Response

from llm_gateway.api.dependencies import gateway_gate
from llm_gateway.config import Settings, Tier
from llm_gateway.observability.logging import bind_log_fields, get_logger
from llm_gateway.providers.base import ProviderAdapter, ProviderRegistry
from llm_gateway.reliability.circuit_breaker import BreakerBoard
from llm_gateway.reliability.fallback import execute_with_fallback
from llm_gateway.reliability.retry import TimeoutBudget
from llm_gateway.router.mapping import RouterService
from llm_gateway.schemas.errors import StreamNotSupported
from llm_gateway.schemas.openai_api import ChatCompletionRequest, ChatCompletionResponse

router = APIRouter()
logger = get_logger(__name__)

_HEADER_TIERS = {"cheap": Tier.CHEAP, "standard": Tier.STANDARD, "premium": Tier.PREMIUM}


def _apply_contract_headers(
    response: Response,
    *,
    cache_hit: bool,
    provider_used: str,
    routing_tier: str,
    cost_usd: float,
) -> None:
    """Attach the gateway's standard observability headers to the HTTP response."""
    response.headers["x-cache-hit"] = "true" if cache_hit else "false"
    response.headers["x-provider-used"] = provider_used
    response.headers["x-routing-tier"] = routing_tier
    response.headers["x-cost-usd"] = f"{cost_usd:.4f}"


def _resolve_route(
    request: ChatCompletionRequest, http_request: Request, router_svc: RouterService | None
) -> tuple[list[ProviderAdapter], str, str]:
    """Resolve `(provider_chain, routing_tier_label, rule_fired)` per DESIGN.md §5.3."""
    header_tier = http_request.headers.get("x-routing-strategy", "").lower().strip()

    if router_svc is not None and header_tier in _HEADER_TIERS:
        tier = _HEADER_TIERS[header_tier]  # the client knows better — let them
        return router_svc.chain_for(tier), tier.value, "header_override"

    if request.model == "mock":
        registry: ProviderRegistry = http_request.app.state.providers
        return [registry.get("mock")], "pinned", "model_pin"

    if router_svc is not None and (pinned := router_svc.pinned(request.model)) is not None:
        return [pinned], "pinned", "model_pin"

    if router_svc is not None:
        target = router_svc.pin_target(request.model)
        if target is not None:  # pin names a provider that isn't registered
            logger.warning(
                "pinned_provider_not_configured",
                model=request.model,
                target=target,
                action="routing_instead",
            )
        decision = router_svc.classify(request)
        return router_svc.chain_for(decision.tier), decision.tier.value, decision.rule_fired

    return http_request.app.state.providers.default_chain(), "auto", "router_disabled"


async def _try_serve_from_cache(
    request: ChatCompletionRequest,
    cache: Any,
    pricing: Any,
    fastapi_response: Response,
) -> tuple[ChatCompletionResponse | None, Any]:
    """Attempt an exact/semantic cache lookup; on hit, bind telemetry and headers."""
    cache_result = await cache.lookup(request)
    if not cache_result.hit:
        return None, cache_result

    # A hit costs $0 and saves what the stored response originally cost: the
    # cached entry carries the model + usage it was served with.
    saved_usd = 0.0
    if pricing is not None:
        saved_usd = pricing.estimate(
            cache_result.response.model, cache_result.response.usage
        ).cost_usd

    usage = cache_result.response.usage
    fields: dict[str, Any] = {
        "model": request.model,
        "provider_used": "cache",
        "routing_tier": "cache",
        "cache_hit": True,
        "cache_layer": cache_result.layer,
        "tokens_in": usage.prompt_tokens,
        "tokens_out": usage.completion_tokens,
        "cost_usd": 0.0,
        "cost_saved_usd": saved_usd,
    }
    if cache_result.similarity is not None:
        fields["similarity_score"] = cache_result.similarity

    bind_log_fields(**fields)
    _apply_contract_headers(
        fastapi_response,
        cache_hit=True,
        provider_used="cache",
        routing_tier="cache",
        cost_usd=0.0,
    )
    return cache_result.response, cache_result


def _bind_near_miss_telemetry(cache_result: Any) -> None:
    """Attach semantic near-miss and verifier-block calibration fields to logs."""
    if cache_result is None or not cache_result.near_miss:
        return
    nm_fields: dict[str, Any] = {"near_miss": True, "similarity_score": cache_result.similarity}
    if cache_result.near_miss_reason is not None:
        nm_fields["near_miss_reason"] = cache_result.near_miss_reason
    if cache_result.guard_reason is not None:
        nm_fields["guard_block"] = cache_result.guard_reason
    bind_log_fields(**nm_fields)


def _price_completion(pricing: Any, completion: ChatCompletionResponse) -> float:
    """Price a provider completion from published rates and provider-reported usage."""
    if pricing is None:
        return 0.0
    estimate = pricing.estimate(completion.model, completion.usage)
    if not estimate.priced:
        bind_log_fields(priced=False)  # never a silent zero (ADR-0008 rule)
    return estimate.cost_usd


@router.post(
    "/v1/chat/completions",
    response_model=ChatCompletionResponse,
    dependencies=[Depends(gateway_gate)],  # auth + rate limit — chat route ONLY
    summary="Create a chat completion (OpenAI-compatible)",
)
async def create_chat_completion(
    request: ChatCompletionRequest,
    fastapi_response: Response,
    http_request: Request,
) -> ChatCompletionResponse:
    # 1. Input contract checks
    if request.stream:
        raise StreamNotSupported()

    dropped = request.dropped_parameters()
    if dropped:
        logger.warning(
            "dropped_parameters", dropped=dropped, note="not supported in v1; not forwarded"
        )

    settings: Settings = http_request.app.state.settings
    router_svc: RouterService | None = getattr(http_request.app.state, "router", None)
    if router_svc is None or not settings.router.enabled:
        router_svc = None
    cache = getattr(http_request.app.state, "cache", None)
    pricing = getattr(http_request.app.state, "pricing", None)
    bypass = http_request.headers.get("x-cache", "").lower() == "bypass"

    # 2. Cache lookup: hits never touch a provider, a router, or a bill
    cache_result = None
    if cache is not None and not bypass:
        cached_response, cache_result = await _try_serve_from_cache(
            request, cache, pricing, fastapi_response
        )
        if cached_response is not None:
            return cached_response

    # 3. Complexity routing
    chain, tier_label, rule_fired = _resolve_route(request, http_request, router_svc)
    bind_log_fields(
        model=request.model,
        provider_chain=[p.name for p in chain],
        routing_tier=tier_label,
        rule_fired=rule_fired,
    )
    _bind_near_miss_telemetry(cache_result)

    # 4. Budgeted fallback execution across the resolved provider chain
    budget = TimeoutBudget(settings.reliability.request_timeout_budget_s)
    breakers: BreakerBoard | None = getattr(http_request.app.state, "breakers", None)
    completion, provider_name = await execute_with_fallback(
        chain, request, budget=budget, settings=settings.reliability, breakers=breakers
    )

    # 5. Write-through cache store (after success only)
    if cache is not None:
        await cache.store(request, completion)

    # 6. Cost attribution and response headers
    cost_usd = _price_completion(pricing, completion)
    usage = completion.usage
    bind_log_fields(
        cache_hit=False,
        provider_used=provider_name,
        tokens_in=usage.prompt_tokens,
        tokens_out=usage.completion_tokens,
        cost_usd=cost_usd,
    )
    _apply_contract_headers(
        fastapi_response,
        cache_hit=False,
        provider_used=provider_name,
        routing_tier=tier_label,
        cost_usd=cost_usd,
    )
    return completion
