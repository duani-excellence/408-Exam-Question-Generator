from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Tuple

from ..settings import Settings
from .retrieve import search_chunks

_TYPE_ALIASES = {
    "single": "single",
    "single-choice": "single",
    "single choice": "single",
    "单选": "single",
    "单选题": "single",
    "单项选择": "single",
    "multiple": "multiple",
    "multiple-choice": "multiple",
    "multiple choice": "multiple",
    "多选": "multiple",
    "多选题": "multiple",
    "多项选择": "multiple",
    "judge": "judge",
    "判断": "judge",
    "判断题": "judge",
    "true/false": "judge",
    "short": "short",
    "简答": "short",
    "简答题": "short",
    "analysis": "analysis",
    "综合": "analysis",
    "分析": "analysis",
    "论述": "analysis",
}


def _as_obj(item: Any) -> Dict[str, Any]:
    if isinstance(item, dict):
        return item
    if isinstance(item, str):
        item = item.strip()
        if not item:
            return {}
        try:
            data = json.loads(item)
            if isinstance(data, list) and data:
                return data[0]
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            return {}
    return {}


def _issue(code: str, detail: str, severity: str, **meta: Any) -> Dict[str, Any]:
    issue = {"code": code, "detail": detail, "severity": severity}
    issue.update(meta)
    return issue


def _normalize_type(raw: str) -> str:
    key = raw.strip().lower()
    return _TYPE_ALIASES.get(key, key)


def _build_similarity_query(stem: str, options: List[Any]) -> str:
    parts: List[str] = []
    if stem:
        parts.append(stem)
    if options:
        parts.append(" ".join(str(o) for o in options))
    return "\n".join(parts).strip()


def _check_similarity(stem: str, options: List[Any], settings: Settings) -> Tuple[bool, float, str, str]:
    query = _build_similarity_query(stem, options)
    if len(query) < settings.audit_sim_min_chars:
        return True, 0.0, "", ""

    info = search_chunks(query, top_k=settings.audit_sim_top_k)
    if info.get("status") != "success":
        return True, 0.0, "", ""

    results = info.get("results", [])
    if not results:
        return True, 0.0, "", ""

    score, chunk = results[0]
    source = str(chunk.metadata.get("source", ""))
    backend = str(info.get("backend", ""))
    return score < settings.audit_sim_threshold, float(score), source, backend


def _infer_label_from_option_text(answer_text: str, options: List[Any]) -> str | None:
    if not options:
        return None
    target = answer_text.strip()
    if not target:
        return None
    for i, opt in enumerate(options):
        if str(opt).strip() == target:
            return chr(ord("A") + i)
    return None


def audit_question(item: Any) -> Dict[str, Any]:
    q = _as_obj(item)
    settings = Settings()
    issues: List[Dict[str, Any]] = []

    stem = str(q.get("stem", "")).strip()
    options = q.get("options") if isinstance(q.get("options"), list) else []
    answer = q.get("answer")
    explanation = str(q.get("explanation", "")).strip()
    q_type = _normalize_type(str(q.get("type", "single")))

    no_missing = True
    if not stem:
        no_missing = False
        issues.append(_issue("missing_stem", "stem is empty", "high"))
    if not options:
        no_missing = False
        issues.append(_issue("missing_options", "options is empty", "high"))
    if answer is None or (isinstance(answer, str) and not answer.strip()):
        no_missing = False
        issues.append(_issue("missing_answer", "answer is empty", "high"))
    if not explanation:
        no_missing = False
        issues.append(_issue("missing_explanation", "explanation is empty", "medium"))

    unique_correct = True
    valid_label: str | None = None
    if q_type == "single":
        if not isinstance(answer, str):
            unique_correct = False
            issues.append(_issue("invalid_answer", "single-choice answer must be a string", "high"))
        else:
            text = answer.strip()
            letter = text.upper()
            if len(letter) == 1 and letter in ["A", "B", "C", "D", "E", "F"]:
                valid_label = letter
            else:
                mapped = _infer_label_from_option_text(text, options)
                if mapped:
                    valid_label = mapped
                    unique_correct = False
                    issues.append(
                        _issue(
                            "invalid_answer_format",
                            "answer should be option label like A/B/C/D (not the option text)",
                            "medium",
                            mapped_label=mapped,
                        )
                    )
                else:
                    unique_correct = False
                    issues.append(_issue("invalid_answer", "answer must be A/B/C/D...", "high"))

            if valid_label and options:
                idx = ord(valid_label) - ord("A")
                if idx < 0 or idx >= len(options):
                    unique_correct = False
                    issues.append(_issue("answer_out_of_range", "answer does not map to options", "high"))
    elif q_type == "multiple":
        if not isinstance(answer, list) or len(set(answer)) != len(answer):
            unique_correct = False
            issues.append(_issue("invalid_answer", "multiple-choice answer must be a list of unique labels", "high"))

    explanation_consistent = True
    if explanation and options and valid_label:
        idx = ord(valid_label) - ord("A")
        if 0 <= idx < len(options):
            opt_text = str(options[idx]).strip()
            if opt_text and len(opt_text) >= 3:
                if opt_text.lower() not in explanation.lower() and valid_label not in explanation:
                    explanation_consistent = False
                    issues.append(_issue("explanation_mismatch", "explanation does not mention the correct option", "medium"))

    not_too_similar, sim_score, sim_source, sim_backend = _check_similarity(stem, options, settings)
    if not not_too_similar:
        issues.append(
            _issue(
                "too_similar",
                f"max similarity {sim_score:.3f} >= {settings.audit_sim_threshold}",
                "high",
                score=round(sim_score, 4),
                source=sim_source,
                backend=sim_backend,
            )
        )

    checks = {
        "unique_correct": unique_correct,
        "explanation_consistent": explanation_consistent,
        "no_missing_condition": no_missing,
        "not_too_similar": not_too_similar,
    }
    passed = all(checks.values())

    review = {
        "reviewer": "CriticAgent",
        "reviewed_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "revision": 1,
    }

    return {
        "pass": passed,
        "checks": checks,
        "issues": issues,
        "review": review,
    }
