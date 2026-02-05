from __future__ import annotations

from typing import Any, Dict, List, Tuple

from ..settings import Settings
from ..rag.loader import load_documents
from ..rag.chunker import chunk_documents
from ..rag.index import SimpleTfidfIndex
from ..rag.vector_index import EmbeddingIndex
from ..rag.embedder import embed_texts

_tfidf_index: SimpleTfidfIndex | None = None
_vector_index: EmbeddingIndex | None = None


def _load_chunks(settings: Settings):
    docs = load_documents(settings.raw_dir, settings.include_answers_in_context)
    return chunk_documents(docs, settings.chunk_size, settings.chunk_overlap)


def _load_or_build_tfidf() -> SimpleTfidfIndex:
    global _tfidf_index
    if _tfidf_index is not None:
        return _tfidf_index

    settings = Settings()
    if settings.index_path.exists():
        _tfidf_index = SimpleTfidfIndex.load(settings.index_path)
        return _tfidf_index

    chunks = _load_chunks(settings)
    idx = SimpleTfidfIndex()
    idx.build(chunks)
    try:
        idx.save(settings.index_path)
    except Exception:
        pass
    _tfidf_index = idx
    return idx


def _load_or_build_vector() -> EmbeddingIndex | None:
    global _vector_index
    if _vector_index is not None:
        return _vector_index

    settings = Settings()
    if settings.vector_index_path.exists():
        try:
            idx = EmbeddingIndex.load(settings.vector_index_path)
            if idx.model == settings.embed_model:
                _vector_index = idx
                return idx
        except Exception:
            pass

    try:
        chunks = _load_chunks(settings)
        texts = [c.text for c in chunks]
        vectors = embed_texts(
            texts,
            task_type=settings.embed_task_doc,
            model=settings.embed_model,
            batch_size=settings.embed_batch_size,
        )
        idx = EmbeddingIndex(chunks, vectors, settings.embed_model)
        try:
            idx.save(settings.vector_index_path)
        except Exception:
            pass
        _vector_index = idx
        return idx
    except Exception:
        return None


def search_chunks(query: str, top_k: int | None = None) -> Dict[str, Any]:
    settings = Settings()
    if not query or not query.strip():
        return {"status": "error", "message": "empty query"}

    k = top_k or settings.top_k

    if settings.use_vector_retrieval:
        v_idx = _load_or_build_vector()
        if v_idx is not None:
            try:
                results = v_idx.search(query, top_k=k, task_type=settings.embed_task_query)
                return {"status": "success", "backend": "vector", "top_k": k, "results": results}
            except Exception:
                pass

    tfidf_idx = _load_or_build_tfidf()
    results = tfidf_idx.search(query, top_k=k)
    return {"status": "success", "backend": "tfidf", "top_k": k, "results": results}


def retrieve_context(query: str, top_k: int | None = None) -> Dict[str, Any]:
    info = search_chunks(query, top_k=top_k)
    if info.get("status") != "success":
        return info

    results = info.get("results", [])
    chunks_out = []
    lines: List[str] = []
    for rank, (score, chunk) in enumerate(results, start=1):
        meta = dict(chunk.metadata)
        chunks_out.append({
            "rank": rank,
            "score": round(float(score), 4),
            "text": chunk.text,
            "source": meta.get("source", ""),
        })
        lines.append(f"[{rank}] {chunk.text}")

    return {
        "status": "success",
        "query": query,
        "top_k": info.get("top_k"),
        "backend": info.get("backend"),
        "context": "\n\n".join(lines),
        "chunks": chunks_out,
    }
