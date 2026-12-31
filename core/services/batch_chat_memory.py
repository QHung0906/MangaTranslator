"""Bounded context state and metadata extraction for Batch Chat sessions."""

from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

from core.terminology import (
    GLOSSARY_DIR,
    default_glossary_path,
    format_glossary_section,
    load_terms,
    record_new_terms,
    split_new_terms,
)

ADDRESSING_TABLE_MARKER = "ADDRESSING TABLE:"
BATCH_SUMMARY_MARKER = "BATCH SUMMARY:"

_NEW_TERMS_LINE_RE = re.compile(
    r"(?im)^[ \t#*`>-]*new terms[ \t*`]*(?::[ \t*`]*(.*)|$)"
)
_ADDRESSING_LINE_RE = re.compile(
    r"(?im)^[ \t#*`>-]*addressing table[ \t*`]*(?::[ \t*`]*(.*)|$)"
)
_SUMMARY_LINE_RE = re.compile(
    r"(?im)^[ \t#*`>-]*batch summary[ \t*`]*(?::[ \t*`]*(.*)|$)"
)
_FILE_HEADER_RE = re.compile(
    r"^(?:#{1,4}\s*)?([a-zA-Z0-9_\-.]+\.(?:png|jpg|jpeg|webp))\s*:?$",
    re.IGNORECASE,
)
_UNSAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9_\-]+")
_state_lock = threading.RLock()


def derive_series_name_from_files(file_list: list[str]) -> str:
    """Derive a safe glossary file prefix from the first image name."""
    if not file_list:
        return "batch_chat"
    stem = Path(file_list[0]).stem
    # Strip trailing page numbers like _001 or -01 so chapter files share a cleaner stem
    trimmed = re.sub(r"[_\-\s]*\d+$", "", stem).strip() or stem
    safe = _UNSAFE_NAME_RE.sub("_", trimmed).strip("_")
    return safe[:60] or "batch_chat"


def resolve_batch_chat_glossary_path(
    file_list: list[str], preferred_path: str = ""
) -> Path:
    """Return the configured glossary path or a default per-batch path."""
    cleaned = (preferred_path or "").strip().strip('"')
    if cleaned:
        return Path(cleaned)
    return default_glossary_path(derive_series_name_from_files(file_list))


def context_state_path(glossary_path: str | Path) -> Path:
    path = Path(glossary_path)
    return path.with_name(path.name + ".context.json")


def cap_story_summary(summary: str, max_chars: int = 1200) -> str:
    cleaned = (summary or "").strip()
    if len(cleaned) <= max_chars:
        return cleaned
    lines = [line for line in cleaned.splitlines() if line.strip()]
    kept: list[str] = []
    total = 0
    for line in reversed(lines):
        if total + len(line) + 1 > max_chars and kept:
            break
        kept.append(line)
        total += len(line) + 1
    return "\n".join(reversed(kept))[-max_chars:].strip()


def load_chat_context_state(glossary_path: str | Path) -> dict[str, str]:
    """Load persisted addressing table, rolling summary, and last page snippet."""
    path = context_state_path(glossary_path)
    defaults = {
        "addressing_table": "",
        "story_summary": "",
        "last_page_name": "",
        "last_page_text": "",
    }
    try:
        with _state_lock:
            raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return defaults
    if not isinstance(raw, dict):
        return defaults
    return {key: str(raw.get(key) or "") for key in defaults}


def save_chat_context_state(
    glossary_path: str | Path,
    *,
    addressing_table: str = "",
    story_summary: str = "",
    last_page_name: str = "",
    last_page_text: str = "",
) -> None:
    """Atomically save Batch Chat sidecar context next to the glossary file."""
    path = context_state_path(glossary_path)
    payload = {
        "addressing_table": (addressing_table or "").strip(),
        "story_summary": cap_story_summary(story_summary),
        "last_page_name": (last_page_name or "").strip(),
        "last_page_text": (last_page_text or "").strip(),
    }
    with _state_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_name(path.name + ".tmp")
        try:
            tmp_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            os.replace(tmp_path, path)
        finally:
            tmp_path.unlink(missing_ok=True)


def _strip_trailing_fence(text: str) -> str:
    head = text.rstrip()
    while "\n" in head and head.rsplit("\n", 1)[1].strip().startswith("```"):
        head = head.rsplit("\n", 1)[0].rstrip()
    if head.strip().startswith("```") and "\n" not in head:
        return ""
    return head


def _clean_metadata_block(text: str) -> str:
    lines = []
    for line in text.splitlines():
        if line.strip().startswith("```"):
            continue
        lines.append(line.rstrip())
    return "\n".join(lines).strip()


def split_chat_metadata(
    response_text: str | None,
) -> tuple[str, list[tuple[str, str]], str, str]:
    """Strip trailing NEW TERMS / ADDRESSING TABLE / BATCH SUMMARY blocks.

    Returns (clean_text, new_terms, addressing_table, batch_summary).
    """
    text = response_text or ""
    matches: list[tuple[int, int, str, str]] = []
    for kind, pattern in (
        ("new_terms", _NEW_TERMS_LINE_RE),
        ("addressing_table", _ADDRESSING_LINE_RE),
        ("batch_summary", _SUMMARY_LINE_RE),
    ):
        match = pattern.search(text)
        if match:
            matches.append((match.start(), match.end(), kind, match.group(1) or ""))

    if not matches:
        return text, [], "", ""

    matches.sort(key=lambda item: item[0])
    clean_text = _strip_trailing_fence(text[: matches[0][0]])
    sections: dict[str, str] = {}
    for idx, (_start, end, kind, inline_rest) in enumerate(matches):
        next_start = matches[idx + 1][0] if idx + 1 < len(matches) else len(text)
        body = text[end:next_start]
        combined = f"{inline_rest}\n{body}" if inline_rest.strip() else body
        sections[kind] = _clean_metadata_block(combined)

    new_terms: list[tuple[str, str]] = []
    if sections.get("new_terms"):
        _, new_terms = split_new_terms(f"NEW TERMS:\n{sections['new_terms']}")

    return (
        clean_text,
        new_terms,
        sections.get("addressing_table", ""),
        cap_story_summary(sections.get("batch_summary", "")),
    )


def extract_last_page_block(batch_text: str) -> tuple[str, str]:
    """Extract the last translated page block (with at least one `||` line)."""
    if not batch_text:
        return "", ""
    blocks: list[tuple[str, list[str]]] = []
    current_file = ""
    current_lines: list[str] = []
    for raw_line in batch_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = _FILE_HEADER_RE.match(line)
        if match:
            if current_file and current_lines:
                blocks.append((current_file, current_lines))
            current_file = match.group(1).strip()
            current_lines = []
        elif current_file and "||" in line:
            current_lines.append(line)
    if current_file and current_lines:
        blocks.append((current_file, current_lines))
    if not blocks:
        return "", ""
    name, lines = blocks[-1]
    return name, "\n".join(lines)


def format_bounded_batch_context(
    glossary_terms: dict[str, str] | None = None,
    addressing_table: str = "",
    story_summary: str = "",
    last_page_name: str = "",
    last_page_text: str = "",
) -> str:
    """Build compact XML context blocks for stateless Batch Chat chunk calls."""
    parts: list[str] = []
    glossary_block = format_glossary_section(glossary_terms or {}).strip()
    if glossary_block:
        parts.append(glossary_block)
    if addressing_table and addressing_table.strip():
        parts.append(
            f"<addressing_rules>\n{addressing_table.strip()}\n</addressing_rules>"
        )
    if story_summary and story_summary.strip():
        parts.append(
            f"<story_summary>\n{cap_story_summary(story_summary)}\n</story_summary>"
        )
    if last_page_text and last_page_text.strip():
        header = (
            f"### Previous page, 1 back ({last_page_name})"
            if last_page_name
            else "### Previous page, 1 back"
        )
        parts.append(
            "<previous_pages>\n"
            "Reference only — do not translate or renumber.\n"
            f"{header}\n{last_page_text.strip()}\n"
            "</previous_pages>"
        )
    return "\n\n".join(parts)


__all__ = [
    "ADDRESSING_TABLE_MARKER",
    "BATCH_SUMMARY_MARKER",
    "GLOSSARY_DIR",
    "cap_story_summary",
    "context_state_path",
    "derive_series_name_from_files",
    "extract_last_page_block",
    "format_bounded_batch_context",
    "load_chat_context_state",
    "load_terms",
    "record_new_terms",
    "resolve_batch_chat_glossary_path",
    "save_chat_context_state",
    "split_chat_metadata",
]
