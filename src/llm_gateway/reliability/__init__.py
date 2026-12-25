"""Resilience primitives protecting upstream provider calls.

- `retry.py`: Exponential backoff with jitter inside a shared `TimeoutBudget`.
- `circuit_breaker.py`: Per-provider CLOSED / OPEN / HALF_OPEN state machine.
- `fallback.py`: Ordered provider-chain walker combining retries and breakers.
- `rate_limiter.py`: Fail-open Redis token-bucket limiter per API key.
"""
