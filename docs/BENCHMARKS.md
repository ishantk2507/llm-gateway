# Benchmarks & Semantic Cache Evaluation

Every cache and routing claim in this repository is reproducible from committed evaluation datasets and runnable scripts.

## 1. Semantic Cache Verification Bake-Off (101-Pair Full Sweep)

**Dataset:** [`evals/cache_golden_set.jsonl`](../evals/cache_golden_set.jsonl) (**101 labeled pairs**: 61 hard adversarial flips covering single-adjective changes, negations, directional swaps, operators, decimals/units/versions, domain nouns, and non-Latin scripts + 40 paraphrases including contractions, numeric formatting, and true synonyms).

**Why FPR and F0.5 matter more than plain Macro F1:**
In semantic caching, error costs are asymmetric. A false negative (miss) pays one normal LLM call, while a false positive serves the **wrong answer silently**. We therefore track **False Positive Rate (FPR)**, **Precision**, **F0.5** (weighting precision 4x over recall), **Recall**, **Macro F1**, and **average verification latency (ms)**.

### Measured Results — MiniLM (`all-MiniLM-L6-v2`) Full Sweep (2026-12-25)

| Strategy | Cosine Threshold | Precision | Recall | F0.5 | Macro F1 | FPR (Wrong Answers) | Avg Verify (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `cosine_only` (old baseline) | 0.95 | 55.32% | 65.00% | 57.02% | 64.67% | **34.43% (21 FPs)** | 0.000 |
| `cosine_only` (strictest) | 0.97 | 56.67% | 42.50% | 53.12% | 60.65% | **21.31% (13 FPs)** | 0.000 |
| `cosine + l1:rare_word_and_constraints` | **0.88–0.90** | **100.00%** | 87.50% | **97.22%** | **94.70%** | **0.00% (0 FPs)** | **0.112** |
| `cosine + hybrid:cross_encoder` (`quora-distilroberta-base`, thr 0.75) | 0.90 | 87.88% | 72.50% | 84.30% | 83.91% | 6.56% (4 FPs) | 65.090 |
| `cosine + hybrid:onnx` (`albert-duplicate-onnx`, thr 0.75) | 0.90 | 87.80% | **90.00%** | 88.24% | 90.73% | 8.20% (5 FPs) | 46.892 |

### Why Cosine Similarity Fails on Real Adversarial Prompts (Measured MiniLM Scores)

| Stored Prompt | Query Prompt | MiniLM Cosine | L1 Guard Outcome |
|---|---|---:|---|
| `"Export JSON to Redis"` | `"Export JSON from Redis"` | **0.9968** | Blocked (`rare_word_mismatch`) |
| `"如何反转单链表？"` | `"如何反转双向链表？"` | **0.9949** | Blocked (Unicode CJK tokens) |
| `"Migrate from PostgreSQL to MySQL"` | `"Migrate from MySQL to PostgreSQL"` | **0.9930** | Blocked (`directional_mismatch`) |
| `"Allow admin but not guest"` | `"Allow guest but not admin"` | **0.9918** | Blocked (`directional_mismatch`) |
| `"Write a Python function that reverses a linked list."` | `"...reverses a doubely linked list."` | **0.9907** | Blocked (`rare_word_mismatch`) |
| `"Filter rows matching alpha and beta"` | `"Filter rows matching alpha or beta"` | **0.9871** | Blocked (`rare_word_mismatch`) |
| `"Convert USD to INR"` | `"Convert INR to USD"` | **0.9848** | Blocked (`directional_mismatch`) |
| `"What were the top AI breakthroughs in 2023?"` | `"...in 2024?"` | **0.9843** | Blocked (`numeric_mismatch`) |
| `"Allocate 10GB of RAM"` | `"Allocate 10MB of RAM"` | **0.9770** | Blocked (`numeric_mismatch`) |
| `"Convert -40 Celsius to Fahrenheit"` | `"Convert 40 Celsius to Fahrenheit"` | **0.9723** | Blocked (`numeric_mismatch`) |

### Key Takeaways

1. **Cosine-only is unusable on hard adversarial traffic:** At `0.95`, MiniLM leaks **34.43% FPR (21 wrong answers)**—even at `0.97`, it still leaks **21.31% FPR (13 wrong answers)** while recall collapses to 42.5%.
2. **Cosine (0.88–0.90) + L1 guard achieves 0.00% FPR & 97.22% F0.5 in 0.112 ms:** Lowering retrieval from `0.95` to `0.88–0.90` while gating with the hardened L1 verifier cuts FPR from **34.43% -> 0.00%** and boosts recall from **65.0% -> 87.5%**. The 5 missed paraphrases are pure synonym rewrites (e.g., `"How fast does light travel?"` vs. `"What is the speed of light?"`).
3. **ONNX vs. PyTorch Cross-Encoder:** Fronted by our L1 constraint gate, ONNX (`46.89 ms`) ran **~1.4x faster** than PyTorch (`65.09 ms`) and achieved the highest recall (**90.00%**) by recovering synonym paraphrases, at an 8.20% FPR tradeoff on off-the-shelf Quora weights (tunable via `GW_CACHE__ONNX_THRESHOLD`).

### Reproduce on Any Device

```bash
uv sync --extra onnx
uv run python benchmarks/threshold_sweep.py --backend all
```

Full sweep outputs live in [`benchmarks/results/threshold_sweep.md`](../benchmarks/results/threshold_sweep.md) and [`benchmarks/results/threshold_sweep.json`](../benchmarks/results/threshold_sweep.json).

## 2. Complexity Router Evaluation

See [`docs/ROUTER_EVAL.md`](ROUTER_EVAL.md) — **0.940 Macro F1** across **1,154 hand-labeled prompts** (`evals/golden_set.jsonl`), reproducible with `uv run python evals/run_router_eval.py`.