"""Deterministic prompt-complexity routing (ADR-0001).

- `features.py`: Zero-latency structural and keyword feature extraction.
- `classifier.py`: YAML-driven rule evaluator mapping prompts to CHEAP,
  STANDARD, or PREMIUM tiers with transparent `rule_fired` attribution.
- `mapping.py`: Tier-to-provider fallback chains and explicit model pins.
"""
