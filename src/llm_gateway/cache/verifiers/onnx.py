"""L2 ONNX Runtime Cross-Encoder verifier (CPU-optimized).

Runs the same pairwise Cross-Encoder architecture compiled to an ``.onnx``
graph (for example ``GPTCache/albert-duplicate-onnx`` or a locally exported
INT8 MiniLM cross-encoder). Much lighter and ~2-4x faster on CPU than PyTorch.

Requires optional runtime packages (``onnxruntime`` + ``transformers`` or
``tokenizers``) only when this backend is actually instantiated without an
injected test ``scorer``.
"""

from __future__ import annotations

import asyncio
import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from llm_gateway.cache.verifiers.base import VerificationResult


def _softmax_positive(logits: list[float]) -> float:
    if len(logits) == 1:
        val = float(logits[0])
        return val if 0.0 <= val <= 1.0 else 1.0 / (1.0 + math.exp(-val))
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    return exps[1] / sum(exps)


class OnnxCrossEncoderVerifier:
    """ONNX Runtime pairwise Cross-Encoder verifier (L2)."""

    name: str = "onnx"
    supports_near_miss_promotion: bool = True

    def __init__(
        self,
        model_id_or_path: str = "GPTCache/albert-duplicate-onnx",
        *,
        onnx_filename: str = "model.onnx",
        threshold: float = 0.75,
        threads: int = 2,
        scorer: Callable[[str, str], float] | None = None,
    ) -> None:
        self._model_id_or_path = model_id_or_path
        self._onnx_filename = onnx_filename
        self._threshold = threshold
        self._executor = ThreadPoolExecutor(
            max_workers=threads, thread_name_prefix="onnx-verifier"
        )
        self._scorer = scorer
        self._session: object | None = None
        self._tokenizer: object | None = None

    def _load_runtime(self) -> tuple[object, object]:
        if self._session is not None and self._tokenizer is not None:
            return self._session, self._tokenizer

        import onnxruntime as ort
        from transformers import AutoTokenizer

        local_path = Path(self._model_id_or_path)
        if local_path.is_file():
            onnx_path = str(local_path)
            tokenizer_source = str(local_path.parent)
        elif local_path.is_dir():
            onnx_path = str(local_path / self._onnx_filename)
            tokenizer_source = str(local_path)
        else:
            from huggingface_hub import hf_hub_download

            onnx_path = hf_hub_download(
                repo_id=self._model_id_or_path, filename=self._onnx_filename
            )
            tokenizer_source = self._model_id_or_path

        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 2
        self._session = ort.InferenceSession(
            onnx_path, sess_options=sess_opts, providers=["CPUExecutionProvider"]
        )
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
        return self._session, self._tokenizer

    def _score_sync(self, stored_prompt: str, query_prompt: str) -> float:
        if self._scorer is not None:
            raw = float(self._scorer(stored_prompt, query_prompt))
            return raw if 0.0 <= raw <= 1.0 else 1.0 / (1.0 + math.exp(-raw))

        import numpy as np

        session, tokenizer = self._load_runtime()
        encoded = tokenizer(  # type: ignore[operator]
            stored_prompt,
            query_prompt,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="np",
        )
        input_names = {inp.name for inp in session.get_inputs()}  # type: ignore[attr-defined]
        feeds = {
            k: np.asarray(v, dtype=np.int64) for k, v in encoded.items() if k in input_names
        }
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
        if not stored_prompt or not query_prompt:
            return VerificationResult(allowed=True, backend=self.name)

        loop = asyncio.get_running_loop()
        prob = await loop.run_in_executor(
            self._executor, self._score_sync, stored_prompt, query_prompt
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
