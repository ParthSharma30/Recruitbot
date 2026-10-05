"""JSON handling for LLM output (spec Sections 8.3 and 11): strip the <scratchpad>, strip code fences, parse."""

from __future__ import annotations

import json
import re
from typing import Any

_SCRATCHPAD_BLOCK = re.compile(r"<scratchpad>.*?</scratchpad>", re.IGNORECASE | re.DOTALL)
_SCRATCHPAD_OPEN = re.compile(r"<scratchpad>.*\Z", re.IGNORECASE | re.DOTALL)
_FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\r?\n?(.*?)```", re.DOTALL)


def strip_scratchpad(text: str) -> str:
    """Remove closed <scratchpad>...</scratchpad> blocks; an unclosed block runs to the end of the text."""
    text = _SCRATCHPAD_BLOCK.sub("", text)
    text = _SCRATCHPAD_OPEN.sub("", text)
    return text.strip()


def strip_code_fences(text: str) -> str:
    match = _FENCE.search(text)
    return match.group(1).strip() if match else text.strip()


def parse_json_object(text: str) -> Any:
    """Parse the JSON object in ``text`` after removing the scratchpad and code fences.

    If the cleaned text is not valid JSON on its own, the substring from the first "{" to the last "}"
    is tried (models sometimes add a sentence around the object). Raw line breaks/tabs inside JSON strings
    are accepted (``strict=False``), since local models often emit them; content is not changed.
    Raises ValueError otherwise.
    """
    cleaned = strip_code_fences(strip_scratchpad(text))
    try:
        return json.loads(cleaned, strict=False)
    except json.JSONDecodeError as first_error:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1], strict=False)
            except json.JSONDecodeError:
                pass
        raise ValueError(f"response is not valid JSON: {first_error.msg} (line {first_error.lineno})") from None
