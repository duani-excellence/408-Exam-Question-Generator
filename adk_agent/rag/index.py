import json
import math
import re
from pathlib import Path
from typing import Dict, List, Tuple

from .types import Chunk


def _tokenize(text: str) -> List[str]:
    text = text.lower()
    latin = re.findall(r"[a-z0-9]+", text)
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    return latin + cjk


def _tf(tokens: List[str]) -> Dict[str, float]:
    counts: Dict[str, int] = {}
    for t in tokens:
        counts[t] = counts.get(t, 0) + 1
    total = float(sum(counts.values())) or 1.0
    return {t: c / total for t, c in counts.items()}


class SimpleTfidfIndex:
    def __init__(self) -> None:
        self.chunks: List[Chunk] = []
        self.idf: Dict[str, float] = {}
        self.doc_vectors: List[Dict[str, float]] = []
        self.doc_norms: List[float] = []

    def build(self, chunks: List[Chunk]) -> None:
        self.chunks = chunks
        df: Dict[str, int] = {}
        doc_tokens: List[List[str]] = []

        for chunk in chunks:
            tokens = _tokenize(chunk.text)
            doc_tokens.append(tokens)
            for t in set(tokens):
                df[t] = df.get(t, 0) + 1

        n_docs = max(1, len(chunks))
        self.idf = {t: math.log((1 + n_docs) / (1 + freq)) + 1.0 for t, freq in df.items()}

        self.doc_vectors = []
        self.doc_norms = []
        for tokens in doc_tokens:
            tf = _tf(tokens)
            vec = {t: tf[t] * self.idf.get(t, 0.0) for t in tf}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self.doc_vectors.append(vec)
            self.doc_norms.append(norm)

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, Chunk]]:
        if not query.strip() or not self.chunks:
            return []
        q_tokens = _tokenize(query)
        q_tf = _tf(q_tokens)
        q_vec = {t: q_tf[t] * self.idf.get(t, 0.0) for t in q_tf}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        scored: List[Tuple[float, Chunk]] = []
        for vec, norm, chunk in zip(self.doc_vectors, self.doc_norms, self.chunks):
            dot = 0.0
            for t, qv in q_vec.items():
                dot += qv * vec.get(t, 0.0)
            score = dot / (q_norm * norm)
            if score > 0:
                scored.append((score, chunk))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

    def save(self, path: Path) -> None:
        data = {
            "chunks": [
                {"text": c.text, "metadata": c.metadata}
                for c in self.chunks
            ]
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "SimpleTfidfIndex":
        data = json.loads(path.read_text(encoding="utf-8"))
        chunks = [Chunk(item["text"], item.get("metadata", {})) for item in data.get("chunks", [])]
        idx = cls()
        idx.build(chunks)
        return idx
