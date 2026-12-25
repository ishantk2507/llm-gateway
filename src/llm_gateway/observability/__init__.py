"""Structured logging, Prometheus metrics, cost attribution, and persistence.

- `logging.py`: structlog JSON/console setup and the central request middleware.
- `metrics.py`: Prometheus counters, histograms, and circuit-breaker gauges.
- `pricing.py`: YAML-backed per-token pricing table (never guesses unpriced models).
- `repository.py`: Async SQLAlchemy request-log persistence (SQLite or Postgres).
"""
