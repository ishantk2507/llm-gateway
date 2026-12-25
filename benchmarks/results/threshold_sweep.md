# Semantic Cache Threshold Sweep & Verifier Bake-Off

_Generated on 2026-12-25 (L1 verifier-only bake-off) across 60 labeled pairs from `evals/cache_golden_set.jsonl`._

| Strategy | Threshold | TP | FP | TN | FN | Precision | Recall | F1 | FPR | Avg Verify (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosine_only_candidate_pass` | n/a | 25 | 35 | 0 | 0 | 41.67% | 100.00% | 58.82% | 100.00% | 0.000 |
| `l1:constraints_only` | n/a | 25 | 26 | 9 | 0 | 49.02% | 100.00% | 65.79% | 74.29% | 0.018 |
| `l1:rare_word_and_constraints` | n/a | 23 | 0 | 35 | 2 | 100.00% | 92.00% | 95.83% | 0.00% | 0.024 |
| `l1:full_containment` | n/a | 23 | 0 | 35 | 2 | 100.00% | 92.00% | 95.83% | 0.00% | 0.048 |
