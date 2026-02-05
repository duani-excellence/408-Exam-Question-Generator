from __future__ import annotations

import json
from typing import Any, Dict, List

from google.genai import types

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse

from .tools.audit import audit_question
from .tools.save_output import save_output


def _parse_payload(payload: Any) -> Any:
    if isinstance(payload, (dict, list)):
        return payload
    if isinstance(payload, str):
        text = payload.strip()
        if not text:
            return None
        if text.startswith("```"):
            # Strip fenced code blocks like ```json ... ```
            lines = text.splitlines()
            if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].startswith("```"):
                text = "\n".join(lines[1:-1]).strip()
        # Try direct parse
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Fallback: extract the first JSON object/array region
            first_obj = text.find("{")
            first_arr = text.find("[")
            if first_obj == -1 and first_arr == -1:
                return None
            if first_obj == -1:
                start = first_arr
                end = text.rfind("]")
            elif first_arr == -1:
                start = first_obj
                end = text.rfind("}")
            else:
                start = min(first_obj, first_arr)
                end = text.rfind("}") if start == first_obj else text.rfind("]")
            if end == -1 or end <= start:
                return None
            snippet = text[start : end + 1]
            try:
                return json.loads(snippet)
            except json.JSONDecodeError:
                return None
    return None


def _add_audit(item: Dict[str, Any]) -> Dict[str, Any]:
    audited = dict(item)
    audited["audit"] = audit_question(item)
    return audited


def critic_before_model_callback(
    callback_context: CallbackContext, llm_request: LlmRequest
) -> LlmResponse | None:
    # Bypass LLM and deterministically audit + save to avoid tool-call loops.
    draft = callback_context.state.get("draft")
    data = _parse_payload(draft)
    if data is None:
        return None

    items: List[Dict[str, Any]]
    if isinstance(data, list):
        items = [x for x in data if isinstance(x, dict)]
        audited = [_add_audit(item) for item in items]
        final: Any = audited
    elif isinstance(data, dict):
        audited = _add_audit(data)
        final = audited
    else:
        return None

    # Save output (tool already strips audit and skips if all failed)
    save_output(final)

    text = json.dumps(final, ensure_ascii=False, indent=2)
    content = types.Content(role="model", parts=[types.Part(text=text)])
    return LlmResponse(content=content)
