"""Two-layer response caching (exact Redis + verified semantic FAISS).

- `policy.py`: Cacheability rules, prompt normalization, model-family bucketing.
- `exact.py`: Layer 1 SHA-256 exact match cache backed by Redis.
- `semantic.py`: Layer 2 FAISS vector search + SQLite payload store with TTL.
- `embedder.py`: Pluggable sentence-transformer / local embedding wrapper.
- `verifiers/`: Modular post-retrieval equivalence verifiers (L1 lexical,
  L2 cross-encoder, L2 ONNX, and L1->L2 hybrid cascade).
- `service.py`: Coordinator composing policy, Layer 1, and Layer 2.
"""
