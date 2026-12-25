"""Semantic cache threshold sweep & verifier backend bake-off (ADR-0007).

Evaluates cosine-only retrieval vs. toggleable verifier backends
(``lexical``, ``cross_encoder``, ``onnx``) across ``evals/cache_golden_set.jsonl``
and writes reproducible results to ``benchmarks/results/threshold_sweep.json``
and ``benchmarks/results/threshold_sweep.md``.

Usage:
    # Full MiniLM threshold sweep + chosen backend(s):
    uv run python benchmarks/threshold_sweep.py --backend all
    uv run python benchmarks/threshold_sweep.py --backend onnx
    uv run python benchmarks/threshold_sweep.py --backend cross_encoder

    # Pure-Python L1 lexical bake-off (zero ML dependencies, runs anywhere):
    python3 benchmarks/threshold_sweep.py --verifier-only
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from llm_gateway.cache.verifiers import (  # noqa: E402
    CacheVerifier,
    CrossEncoderVerifier,
    HybridVerifier,
    LexicalMode,
    LexicalVerifier,
    OnnxCrossEncoderVerifier,
)

DEFAULT_THRESHOLDS = (0.80, 0.85, 0.88, 0.90, 0.92, 0.95, 0.97)
LEXICAL_MODES: tuple[LexicalMode, ...] = (
    "constraints_only",
    "rare_word_and_constraints",
    "full_containment",
)


@dataclass(frozen=True)
class EvalPair:
    stored: str
    query: str
    equivalent: bool
    category: str
    note: str = ""


@dataclass(frozen=True)
class Metrics:
    strategy: str
    threshold: float | None
    tp: int
    fp: int
    tn: int
    fn: int
    precision: float
    recall: float
    f1: float
    f05: float
    macro_f1: float
    fpr: float
    avg_verify_ms: float = 0.0


def load_golden_pairs(path: Path) -> list[EvalPair]:
    pairs: list[EvalPair] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        raw = json.loads(line)
        missing = {"stored", "query", "equivalent", "category"} - raw.keys()
        if missing:
            raise SystemExit(f"{path.name}:{lineno}: missing {sorted(missing)}")
        pairs.append(
            EvalPair(
                stored=raw["stored"],
                query=raw["query"],
                equivalent=bool(raw["equivalent"]),
                category=str(raw["category"]),
                note=str(raw.get("note", "")),
            )
        )
    if not pairs:
        raise SystemExit(f"{path}: no pairs loaded")
    return pairs


def compute_metrics(
    strategy: str,
    threshold: float | None,
    pairs: list[EvalPair],
    predictions: list[bool],
    *,
    avg_verify_ms: float = 0.0,
) -> Metrics:
    tp = fp = tn = fn = 0
    for pair, pred in zip(pairs, predictions, strict=True):
        if pair.equivalent and pred:
            tp += 1
        elif not pair.equivalent and pred:
            fp += 1
        elif not pair.equivalent and not pred:
            tn += 1
        else:
            fn += 1

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    # F0.5 weights precision 4x over recall (penalizing false-positive cache hits).
    beta_sq = 0.25
    f05 = (
        (1 + beta_sq) * precision * recall / (beta_sq * precision + recall)
        if (beta_sq * precision + recall)
        else 0.0
    )
    neg_precision = tn / (tn + fn) if (tn + fn) else 1.0
    neg_recall = tn / (tn + fp) if (tn + fp) else 0.0
    neg_f1 = (
        2 * neg_precision * neg_recall / (neg_precision + neg_recall)
        if (neg_precision + neg_recall)
        else 0.0
    )
    macro_f1 = (f1 + neg_f1) / 2.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return Metrics(
        strategy=strategy,
        threshold=threshold,
        tp=tp,
        fp=fp,
        tn=tn,
        fn=fn,
        precision=round(precision, 4),
        recall=round(recall, 4),
        f1=round(f1, 4),
        f05=round(f05, 4),
        macro_f1=round(macro_f1, 4),
        fpr=round(fpr, 4),
        avg_verify_ms=round(avg_verify_ms, 3),
    )


async def _eval_verifier(
    verifier: CacheVerifier, pairs: list[EvalPair]
) -> tuple[list[bool], list[dict], float]:
    preds: list[bool] = []
    blocks: list[dict] = []
    t0 = time.perf_counter()
    for pair in pairs:
        verdict = await verifier.verify(pair.stored, pair.query)
        preds.append(verdict.allowed)
        if not verdict.allowed:
            blocks.append(
                {
                    "category": pair.category,
                    "equivalent": pair.equivalent,
                    "stored": pair.stored,
                    "query": pair.query,
                    "reason": verdict.reason,
                    "score": verdict.score,
                }
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = elapsed_ms / len(pairs)
    await verifier.aclose()
    return preds, blocks, avg_ms


def run_verifier_only(pairs: list[EvalPair], corpus_path: Path) -> tuple[list[Metrics], dict]:
    """Evaluate L1 lexical modes without loading ML models."""
    results: list[Metrics] = []
    sample_blocks: dict[str, list[dict]] = {}

    results.append(compute_metrics("cosine_only_candidate_pass", None, pairs, [True] * len(pairs)))

    for mode in LEXICAL_MODES:
        verifier = LexicalVerifier(mode=mode, corpus_path=corpus_path)
        preds, blocks, avg_ms = asyncio.run(_eval_verifier(verifier, pairs))
        results.append(compute_metrics(f"l1:{mode}", None, pairs, preds, avg_verify_ms=avg_ms))
        sample_blocks[mode] = blocks

    return results, sample_blocks


def run_full_sweep(
    pairs: list[EvalPair],
    corpus_path: Path,
    model_name: str,
    thresholds: tuple[float, ...],
    backend: str,
    cross_encoder_model: str,
    onnx_model_id: str,
    neural_threshold: float,
) -> tuple[list[Metrics], list[dict]]:
    import numpy as np
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    unique_texts = list(dict.fromkeys([p.stored for p in pairs] + [p.query for p in pairs]))
    vectors = model.encode(unique_texts, normalize_embeddings=True)
    vec_map = {
        text: np.asarray(vec, dtype=np.float32)
        for text, vec in zip(unique_texts, vectors, strict=True)
    }
    similarities = [float(np.dot(vec_map[p.stored], vec_map[p.query])) for p in pairs]

    selected_verifiers: dict[str, CacheVerifier] = {}
    if backend in ("lexical", "all"):
        for mode in LEXICAL_MODES:
            selected_verifiers[f"l1:{mode}"] = LexicalVerifier(mode=mode, corpus_path=corpus_path)
    if backend in ("cross_encoder", "all"):
        selected_verifiers["hybrid:cross_encoder"] = HybridVerifier(
            l1_guard=LexicalVerifier(mode="constraints_only"),
            l2_verifier=CrossEncoderVerifier(
                model_name=cross_encoder_model, threshold=neural_threshold
            ),
        )
    if backend in ("onnx", "all"):
        selected_verifiers["hybrid:onnx"] = HybridVerifier(
            l1_guard=LexicalVerifier(mode="constraints_only"),
            l2_verifier=OnnxCrossEncoderVerifier(
                model_id_or_path=onnx_model_id, threshold=neural_threshold
            ),
        )

    decisions: dict[str, tuple[list[bool], float]] = {}
    for label, verifier in selected_verifiers.items():
        preds, _, avg_ms = asyncio.run(_eval_verifier(verifier, pairs))
        decisions[label] = (preds, avg_ms)

    results: list[Metrics] = []
    for threshold in thresholds:
        cosine_preds = [s >= threshold for s in similarities]
        results.append(compute_metrics("cosine_only", threshold, pairs, cosine_preds))
        for label, (v_preds, avg_ms) in decisions.items():
            combined = [c and v for c, v in zip(cosine_preds, v_preds, strict=True)]
            results.append(
                compute_metrics(f"cosine+{label}", threshold, pairs, combined, avg_verify_ms=avg_ms)
            )

    pair_scores = [
        {
            "category": p.category,
            "equivalent": p.equivalent,
            "cosine": round(sim, 4),
            "stored": p.stored,
            "query": p.query,
        }
        for p, sim in zip(pairs, similarities, strict=True)
    ]
    return results, pair_scores


def render_markdown(results: list[Metrics], *, pair_count: int, mode_label: str) -> str:
    today = datetime.now(UTC).date()
    lines = [
        "# Semantic Cache Threshold Sweep & Verifier Bake-Off",
        "",
        f"_Generated on {today} ({mode_label}) across {pair_count} labeled pairs "
        "from `evals/cache_golden_set.jsonl`._",
        "",
        "| Strategy | Threshold | TP | FP | TN | FN | Precision | Recall "
        "| F0.5 | Macro F1 | FPR | Avg Verify (ms) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        t_str = f"{r.threshold:.2f}" if r.threshold is not None else "n/a"
        lines.append(
            f"| `{r.strategy}` | {t_str} | {r.tp} | {r.fp} | {r.tn} | {r.fn} "
            f"| {r.precision:.2%} | {r.recall:.2%} | {r.f05:.2%} | {r.macro_f1:.2%} "
            f"| {r.fpr:.2%} | {r.avg_verify_ms:.3f} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Semantic cache threshold sweep & verifier bake-off."
    )
    parser.add_argument(
        "--golden-set", type=Path, default=ROOT / "evals" / "cache_golden_set.jsonl"
    )
    parser.add_argument("--corpus", type=Path, default=ROOT / "evals" / "golden_set.jsonl")
    parser.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument(
        "--backend",
        choices=("lexical", "cross_encoder", "onnx", "all"),
        default="all",
        help="Which verifier backend(s) to benchmark in full sweep mode.",
    )
    parser.add_argument("--cross-encoder-model", default="cross-encoder/quora-distilroberta-base")
    parser.add_argument("--onnx-model-id", default="GPTCache/albert-duplicate-onnx")
    parser.add_argument("--neural-threshold", type=float, default=0.75)
    parser.add_argument(
        "--verifier-only",
        action="store_true",
        help="Run pure-Python L1 lexical bake-off without loading ML models.",
    )
    parser.add_argument("--out-dir", type=Path, default=ROOT / "benchmarks" / "results")
    args = parser.parse_args()

    pairs = load_golden_pairs(args.golden_set)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.verifier_only:
        results, sample_blocks = run_verifier_only(pairs, args.corpus)
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "mode": "verifier_only",
            "pair_count": len(pairs),
            "metrics": [asdict(r) for r in results],
            "rare_word_and_constraints_blocks": sample_blocks["rare_word_and_constraints"],
        }
        md = render_markdown(results, pair_count=len(pairs), mode_label="L1 verifier-only bake-off")
    else:
        results, pair_scores = run_full_sweep(
            pairs,
            args.corpus,
            args.model,
            DEFAULT_THRESHOLDS,
            args.backend,
            args.cross_encoder_model,
            args.onnx_model_id,
            args.neural_threshold,
        )
        payload = {
            "generated_at": datetime.now(UTC).isoformat(),
            "mode": f"full_embedding_sweep:{args.backend}",
            "model": args.model,
            "pair_count": len(pairs),
            "metrics": [asdict(r) for r in results],
            "pair_scores": pair_scores,
        }
        md = render_markdown(
            results,
            pair_count=len(pairs),
            mode_label=f"MiniLM full sweep ({args.model}, backend={args.backend})",
        )

    json_path = args.out_dir / "threshold_sweep.json"
    md_path = args.out_dir / "threshold_sweep.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_path.write_text(md, encoding="utf-8")

    print(md)
    print(f"Wrote {json_path} and {md_path}")


if __name__ == "__main__":
    main()
