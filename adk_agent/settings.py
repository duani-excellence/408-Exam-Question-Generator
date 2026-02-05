from dataclasses import dataclass
from pathlib import Path
import os

try:
    from dotenv import load_dotenv
except Exception:
    load_dotenv = None

if load_dotenv is not None:
    # Prefer .env values over inherited environment variables
    load_dotenv(override=True)


@dataclass
class Settings:
    root_dir: Path = Path(__file__).resolve().parents[1]
    data_dir: Path = root_dir / "data"
    raw_dir: Path = data_dir / "raw"
    index_path: Path = data_dir / "index" / "index.json"
    vector_index_path: Path = data_dir / "index" / "vector_index.json"
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    top_k: int = int(os.getenv("RAG_TOP_K", "6"))
    use_vector_retrieval: bool = os.getenv("RAG_USE_VECTOR", "true").lower() == "true"
    embed_model: str = os.getenv("RAG_EMBED_MODEL", "text-embedding-004")
    embed_batch_size: int = int(os.getenv("RAG_EMBED_BATCH", "16"))
    embed_task_doc: str = os.getenv("RAG_EMBED_TASK_DOC", "RETRIEVAL_DOCUMENT")
    embed_task_query: str = os.getenv("RAG_EMBED_TASK_QUERY", "RETRIEVAL_QUERY")
    model: str = os.getenv("ADK_MODEL", "gemini-2.5-flash")
    tool_model: str = os.getenv("ADK_TOOL_MODEL", os.getenv("ADK_MODEL", "gemini-2.5-flash"))
    include_answers_in_context: bool = os.getenv("RAG_INCLUDE_ANSWERS", "false").lower() == "true"
    audit_sim_threshold: float = float(os.getenv("AUDIT_SIM_THRESHOLD", "0.75"))
    audit_sim_top_k: int = int(os.getenv("AUDIT_SIM_TOP_K", "5"))
    audit_sim_min_chars: int = int(os.getenv("AUDIT_SIM_MIN_CHARS", "30"))
    output_dir: Path = Path(os.getenv("OUTPUT_DIR", str(root_dir / "output")))
