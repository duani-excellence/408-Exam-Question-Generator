from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from ..settings import Settings


def _parse_payload(payload: Any) -> Any:
    if isinstance(payload, (dict, list)):
        return payload
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None
    return None


def _strip_audit(item: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = dict(item)
    cleaned.pop("audit", None)
    return cleaned


def _is_audit_pass(item: Dict[str, Any]) -> bool:
    audit = item.get("audit")
    if not isinstance(audit, dict):
        return False
    return bool(audit.get("pass"))


def save_output(payload: Any, output_path: str | None = None) -> Dict[str, Any]:
    settings = Settings()
    data = _parse_payload(payload)
    if data is None:
        return {"status": "error", "message": "invalid payload"}

    items: List[Dict[str, Any]]
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
    elif isinstance(data, dict):
        items = [data]
    else:
        return {"status": "error", "message": "payload must be object or list"}

    passed = [item for item in items if _is_audit_pass(item)]
    cleaned = [_strip_audit(item) for item in passed]
    if not cleaned:
        return {"status": "skipped", "message": "no items passed audit", "count": 0}
    output = cleaned if isinstance(data, list) else cleaned[0]

    out_dir = settings.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if output_path:
        path = Path(output_path)
        if not path.is_absolute():
            path = out_dir / path
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = out_dir / f"output_{stamp}.json"

    path.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "status": "success",
        "path": str(path),
        "count": len(cleaned),
    }
