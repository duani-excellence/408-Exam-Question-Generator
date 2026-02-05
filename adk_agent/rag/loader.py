import json
from pathlib import Path
from typing import Iterable, List, Dict, Any

from .types import Document


def _record_to_text(record: Dict[str, Any], include_answers: bool) -> str:
    parts = []
    stem = record.get("stem") or record.get("question")
    if stem:
        parts.append(f"Stem: {stem}")
    options = record.get("options")
    if isinstance(options, list) and options:
        parts.append("Options: " + " | ".join(str(x) for x in options))
    if include_answers:
        ans = record.get("answer")
        if ans is not None:
            parts.append(f"Answer: {ans}")
        exp = record.get("explanation")
        if exp:
            parts.append(f"Explanation: {exp}")
    tags = record.get("tags")
    if isinstance(tags, list) and tags:
        parts.append("Tags: " + ", ".join(str(x) for x in tags))
    return "\n".join(parts).strip()


def _load_json(path: Path, include_answers: bool) -> Iterable[Document]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    try:
        data = json.loads(text)
    except json.JSONDecodeError:
        return []

    docs = []
    if isinstance(data, list):
        for i, record in enumerate(data):
            if isinstance(record, dict):
                body = _record_to_text(record, include_answers)
                if body:
                    docs.append(Document(body, {"source": str(path), "row": i}))
    elif isinstance(data, dict):
        body = _record_to_text(data, include_answers)
        if body:
            docs.append(Document(body, {"source": str(path)}))
    return docs


def _load_jsonl(path: Path, include_answers: bool) -> Iterable[Document]:
    docs = []
    for i, line in enumerate(path.read_text(encoding="utf-8", errors="ignore").splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(record, dict):
            body = _record_to_text(record, include_answers)
            if body:
                docs.append(Document(body, {"source": str(path), "row": i}))
    return docs


def _load_pdf(path: Path) -> str:
    try:
        from pypdf import PdfReader
    except Exception:
        raise RuntimeError("PDF support requires pypdf. Install it with: pip install pypdf")
    reader = PdfReader(str(path))
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n".join(pages)


def load_documents(raw_dir: Path, include_answers: bool = False) -> List[Document]:
    docs: List[Document] = []
    if not raw_dir.exists():
        return docs

    for path in raw_dir.rglob("*"):
        if path.is_dir():
            continue
        ext = path.suffix.lower()
        if ext in {".txt", ".md"}:
            text = path.read_text(encoding="utf-8", errors="ignore")
            if text.strip():
                docs.append(Document(text, {"source": str(path)}))
        elif ext == ".json":
            docs.extend(_load_json(path, include_answers))
        elif ext == ".jsonl":
            docs.extend(_load_jsonl(path, include_answers))
        elif ext == ".pdf":
            text = _load_pdf(path)
            if text.strip():
                docs.append(Document(text, {"source": str(path)}))
    return docs
