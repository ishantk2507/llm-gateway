# Benchmarks & Semantic Cache Evaluation

Every cache and routing claim in this repository is reproducible from committed evaluation datasets and runnable scripts.

## 1. Semantic Cache Verification Bake-Off

**Dataset:** [`evals/cache_golden_set.jsonl`](../evals/cache_golden_set.jsonl) (expanded to **101 labeled pairs**: 61 adversarial flips covering single-adjective changes, negations, directional swaps, operators, decimals/units/versions, domain nouns, and non-Latin scripts + 40 paraphrases including contractions, numeric formatting, and true synonyms).

**Why FPR and $F_{0.5}$ matter more than plain Macro F1:**
In semantic caching, error costs are asymmetric. A false negative (miss) only pays one normal LLM call, while a false positive serves the **wrong answer silently**. We therefore evaluate **False Positive Rate (FPR)**, **Precision**, **$F_{0.5}$** (penalizing false positives 4x over misses), **Recall**, **Macro F1**, and **average verification latency (ms)**.

### Measured Results — MiniLM (`all-MiniLM-L6-v2`) Full Sweep (60-pair baseline run, 2026-12-25)

| Strategy | Cosine Threshold | Precision | Recall | F1 | FPR (Wrong Answers) | Avg Verify (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `cosine_only` (old baseline) | 0.95 | 78.26% | 72.00% | 75.00% | **14.29% (5 FPs)** | 0.000 |
| `cosine_only` (strictest) | 0.97 | 86.67% | 52.00% | 65.00% | **5.71% (2 FPs)** | 0.000 |
| `cosine + l1:rare_word_and_constraints` | **0.88–0.90** | **100.00%** | **92.00%** | **95.83%** | **0.00% (0 FPs)** | **0.012** |
| `cosine + hybrid:cross_encoder` (`quora-distilroberta-base`, thr 0.75) | 0.95 | 100.00% | 68.00% | 80.95% | 0.00% (0 FPs) | 105.121 |
| `cosine + hybrid:cross_encoder` | 0.85–0.90 | 95.45% | 84.00% | 89.36% | 2.86% (1 FP) | 105.121 |
| `cosine + hybrid:onnx` (`albert-duplicate-onnx`, thr 0.75) | 0.88–0.90 | 83.33% | 100.00% | 90.91% | 14.29% (5 FPs) | 69.500 |

**Key findings:**
1. **Cosine-only fails at every threshold:** At `0.95`, MiniLM still leaks 14.29% FPs (including the ADR-0007 founding incident: `"reverses a linked list"` vs. `"reverses a doubly linked list"` at cosine **0.96**, typo `"doubely"` at **0.99**). Pushing to `0.97` cuts recall to 52% and *still* leaks 5.71% FPs.
2. **Lowering retrieval threshold + deterministic L1 guard wins on both safety and latency:** At cosine `0.88–0.90`, `l1:rare_word_and_constraints` reduced FPR from **14.29% -> 0.00%** while lifting recall from **72% -> 92%** in **0.012 ms**.
3. **ONNX vs. PyTorch Cross-Encoder:** ONNX Runtime (`69.5 ms`) ran **~1.5x faster** on CPU than PyTorch (`105.1 ms`), but both off-the-shelf Quora-trained models require higher neural thresholds (`0.90+`) or domain fine-tuning to stop leaking technical prompt flips.

### Reproduce on Any Device

```bash
# Install base + optional ONNX extras cleanly:
uv sync --extra onnx

# Full MiniLM + L1 + PyTorch Cross-Encoder + ONNX sweep (101-pair golden set):
uv run python benchmarks/threshold_sweep.py --backend all

# Or pure-Python L1 verifier-only bake-off (zero ML downloads):
PYTHONPATH=src python3 benchmarks/threshold_sweep.py --verifier-only
```

Raw outputs are written to [`benchmarks/results/threshold_sweep.md`](../benchmarks/results/threshold_sweep.md) and [`benchmarks/results/threshold_sweep.json`](../benchmarks/results/threshold_sweep.json).

## 2. Complexity Router Evaluation

See [`docs/ROUTER_EVAL.md`](ROUTER_EVAL.md) — **0.940 Macro F1** across **1,154 hand-labeled prompts** (`evals/golden_set.jsonl`), reproducible with `uv run python evals/run_router_eval.py`.