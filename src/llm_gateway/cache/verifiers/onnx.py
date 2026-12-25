"""L2 ONNX Runtime Cross-Encoder verifier (CPU-optimized & cross-device safe).

Runs the same pairwise Cross-Encoder architecture compiled to an ``.onnx``
graph (for example ``GPTCache/albert-duplicate-onnx`` or a locally exported
INT8 MiniLM cross-encoder). Lighter and faster on CPU than PyTorch.

Install optional ONNX extras on any machine with:
    uv sync --extra onnx
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm_gateway.cache.verifiers.base import VerificationResult

# HF repos that ship only `.onnx` weights without tokenizer files.
_DEFAULT_TOKENIZERS: dict[str, str] = {
    "GPTCache/albert-duplicate-onnx": "albert-base-v2",
}


def _safe_sigmoid(val: float) -> float:
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"non-finite onnx logit: {val!r}")
    if fval <= -500.0:
        return 0.0
    if fval >= 500.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-fval))


def _clamp_probability(raw: float) -> float:
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"non-finite onnx score: {raw!r}")
    if val <= 0.0:
        return 0.0
    if val >= 1.0:
        return 1.0
    return val


def _softmax_positive(logits: list[float]) -> float:
    vals = [float(x) for x in logits]
    if any(not math.isfinite(v) for v in vals):
        raise ValueError(f"non-finite onnx logits: {logits!r}")
    if len(vals) == 1:
        val = vals[0]
        return val if 0.0 <= val <= 1.0 else _safe_sigmoid(val)
    # Some exported ONNX graphs (e.g. GPTCache/albert-duplicate-onnx) already
    # include a final Softmax node and output [p_neg, p_pos] summing to 1.0.
    if (
        len(vals) == 2
        and all(0.0 <= x <= 1.0 for x in vals)
        and abs((vals[0] + vals[1]) - 1.0) < 1e-3
    ):
        return vals[1]
    m = max(vals)
    exps = [math.exp(max(-500.0, x - m)) for x in vals]
    total = sum(exps)
    if total == 0.0:
        return 0.0
    return exps[1] / total


class OnnxCrossEncoderVerifier:
    """ONNX Runtime pairwise Cross-Encoder verifier (L2)."""

    name: str = "onnx"
    supports_near_miss_promotion: bool = True

    def __init__(
        self,
        model_id_or_path: str = "GPTCache/albert-duplicate-onnx",
        *,
        onnx_filename: str = "model.onnx",
        tokenizer_id: str | None = None,
        threshold: float = 0.75,
        threads: int = 2,
        scorer: Callable[[str, str], float] | None = None,
    ) -> None:
        self._model_id_or_path = model_id_or_path
        self._onnx_filename = onnx_filename
        self._tokenizer_id = tokenizer_id
        self._threshold = threshold
        self._threads = threads
        self._executor = ThreadPoolExecutor(
            max_workers=threads, thread_name_prefix="onnx-verifier"
        )
        self._scorer = scorer
        self._session: object | None = None
        self._tokenizer: object | None = None

    def _load_runtime(self) -> tuple[object, object]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer

        try:
            import onnxruntime as ort
            from transformers import AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "OnnxCrossEncoderVerifier requires optional ONNX extras — "
                "install them with `uv sync --extra onnx`"
            ) from exc

        local_path = Path(self._model_id_or_path)
        if local_path.is_file():
            onnx_path = str(local_path)
            default_tokenizer = str(local_path.parent)
        elif local_path.is_dir():
            onnx_path = str(local_path / self._onnx_filename)
            default_tokenizer = str(local_path)
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(
                repo_id=self._model_id_or_path, filename=self._onnx_filename
            )
            default_tokenizer = _DEFAULT_TOKENIZERS.get(
                self._model_id_or_path, self._model_id_or_path
            )

        tokenizer_source = self._tokenizer_id or default_tokenizer
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = self._threads
        available = ort.get_available_providers()
        providers = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else available
        self._session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=providers
        )
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        return self._session, self._tokenizer

    def _score_sync(self, stored_prompt: str, query_prompt: str) -> float:
        if self._scorer is not None:
            return _clamp_probability(float(self._scorer(stored_prompt, query_prompt)))

        import numpy as np

        session, tokenizer = self._load_runtime()
        encoded = tokenizer(  # type: ignore[operator]
            stored_prompt,
            query_prompt,
            padding=True,
            truncation=True,
            max_length=256,
            return_token_type_ids=True,
            return_tensors="np",
        )
        input_names = {inp.name for inp in session.get_inputs()}  # type: ignore[attr-defined]
        feeds = {
            k: np.asarray(v, dtype=np.int64) for k, v in encoded.items() if k in input_names
        }
        if "token_type_ids" in input_names and "token_type_ids" not in feeds:
            feeds["token_type_ids"] = np.zeros_like(feeds["input_ids"], dtype=np.int64)
        outputs = session.run(None, feeds)  # type: ignore[attr-defined]
        logits = [float(x) for x in outputs[0][0]]
        return _softmax_positive(logits)

    async def verify(
        self,
        stored_prompt: str,
        query_prompt: str,
        *,
        similarity: float | None = None,
    ) -> VerificationResult:
        if not query_prompt or not query_prompt.strip():
            return VerificationResult(
                allowed=False, reason="onnx_reject(empty_query)", backend=self.name
            )
        if stored_prompt == "":
            return VerificationResult(allowed=True, backend=self.name)
        if not stored_prompt.strip():
            return VerificationResult(
                allowed=False, reason="onnx_reject(empty_stored_prompt)", backend=self.name
            )

        loop = asyncio.get_running_loop()
        try:
            prob = await loop.run_in_executor(
                self._executor, self._score_sync, stored_prompt, query_prompt
            )
        except ValueError as exc:
            return VerificationResult(
                allowed=False,
                score=None,
                reason=f"onnx_reject({exc})",
                backend=self.name,
            )

        if prob >= self._threshold:
            return VerificationResult(allowed=True, score=round(prob, 4), backend=self.name)
        return VerificationResult(
            allowed=False,
            score=round(prob, 4),
            reason=f"onnx_reject(score={prob:.3f}<{self._threshold:.2f})",
            backend=self.name,
        )

    async def aclose(self) -> None:
        self._executor.shutdown(wait=False)
