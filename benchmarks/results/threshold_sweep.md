# Semantic Cache Threshold Sweep & Verifier Bake-Off

_Generated on 2026-12-25 (L1 verifier-only bake-off) across 101 labeled pairs from `evals/cache_golden_set.jsonl`._

| Strategy | Threshold | TP | FP | TN | FN | Precision | Recall | F0.5 | Macro F1 | FPR | Avg Verify (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `cosine_only_candidate_pass` | n/a | 40 | 61 | 0 | 0 | 39.60% | 100.00% | 45.05% | 28.37% | 100.00% | 0.000 |
| `l1:constraints_only` | n/a | 40 | 17 | 44 | 0 | 70.18% | 100.00% | 74.63% | 83.14% | 27.87% | 0.153 |
| `l1:rare_word_and_constraints` | n/a | 35 | 0 | 61 | 5 | 100.00% | 87.50% | 97.22% | 94.70% | 0.00% | 0.153 |
| `l1:full_containment` | n/a | 35 | 0 | 61 | 5 | 100.00% | 87.50% | 97.22% | 94.70% | 0.00% | 0.156 |
