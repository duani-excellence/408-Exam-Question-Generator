from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Tuple

from .types import Chunk
from .embedder import embed_texts


def _dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _norm(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a)) or 1.0


class EmbeddingIndex:
    def __init__(self, chunks: List[Chunk], vectors: List[List[float]], model: str) -> None:
        self.chunks = chunks
        self.vectors = vectors
        self.model = model
        self.norms = [_norm(v) for v in vectors]

    def search(self, query: str, top_k: int = 5, task_type: str | None = None) -> List[Tuple[float, Chunk]]:
        if not query.strip() or not self.chunks:
            return []

        q_vec = embed_texts([query], task_type=task_type, model=self.model)[0]
        q_norm = _norm(q_vec)

        scored: List[Tuple[float, Chunk]] = []
        for vec, norm, chunk in zip(self.vectors, self.norms, self.chunks):
            score = _dot(q_vec, vec) / (q_norm * norm)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        data = {
            "model": self.model,
            "chunks": [{"text": c.text, "metadata": c.metadata} for c in self.chunks],
            "embeddings": self.vectors,
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "EmbeddingIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(item["text"], item.get("metadata", {})) for item in data.get("chunks", [])]
        vectors = data.get("embeddings", [])
        model = data.get("model", "")
        return cls(chunks, vectors, model)
