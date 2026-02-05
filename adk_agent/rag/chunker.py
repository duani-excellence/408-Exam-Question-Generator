import re
from typing import List

from .types import Document, Chunk


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 120) -> List[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return []
    chunks = []
    start = 0
    length = len(clean)
    while start < length:
        end = min(start + chunk_size, length)
        chunks.append(clean[start:end])
        if end >= length:
            break
        start = max(0, end - overlap)
    return chunks


def chunk_documents(docs: List[Document], chunk_size: int, overlap: int) -> List[Chunk]:
    chunks: List[Chunk] = []
    for doc in docs:
        for i, piece in enumerate(chunk_text(doc.text, chunk_size, overlap)):
            meta = dict(doc.metadata)
            meta["chunk"] = i
            chunks.append(Chunk(piece, meta))
    return chunks
