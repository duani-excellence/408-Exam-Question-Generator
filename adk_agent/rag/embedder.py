from __future__ import annotations

import os
from typing import Iterable, List

from google import genai

from ..settings import Settings

_client = None


def _get_client(settings: Settings) -> genai.Client:
    global _client
    if _client is not None:
        return _client

    api_key = os.getenv("GOOGLE_API_KEY")
    project = os.getenv("GOOGLE_CLOUD_PROJECT") or os.getenv("GOOGLE_PROJECT")
    location = os.getenv("GOOGLE_CLOUD_LOCATION") or os.getenv("GOOGLE_LOCATION")

    if api_key:
        _client = genai.Client(api_key=api_key)
        return _client

    if project and location:
        _client = genai.Client(vertexai=True, project=project, location=location)
        return _client

    raise RuntimeError("Missing GOOGLE_API_KEY (or GOOGLE_CLOUD_PROJECT + GOOGLE_CLOUD_LOCATION).")


def _batched(items: List[str], batch_size: int) -> Iterable[List[str]]:
    if batch_size <= 0:
        batch_size = 16
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def embed_texts(
    texts: List[str],
    *,
    task_type: str | None = None,
    model: str | None = None,
    batch_size: int | None = None,
) -> List[List[float]]:
    if not texts:
        return []

    settings = Settings()
    model_name = model or settings.embed_model
    batch = batch_size or settings.embed_batch_size
    client = _get_client(settings)

    vectors: List[List[float]] = []
    for chunk in _batched(texts, batch):
        config = {"task_type": task_type} if task_type else None
        resp = client.models.embed_content(
            model=model_name,
            contents=chunk,
            config=config,
        )
        embeddings = resp.embeddings or []
        for emb in embeddings:
            if isinstance(emb, dict):
                values = emb.get("values") or []
            else:
                values = getattr(emb, "values", None) or []
            vectors.append(list(values))

    if len(vectors) != len(texts):
        raise RuntimeError("Embedding count mismatch. Check embed_content response size.")

    return vectors
