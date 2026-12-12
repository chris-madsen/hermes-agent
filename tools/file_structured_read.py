"""Bounded structured projections for the native read_file tool.

No file-system access here: file_tools performs the ordinary path/device/secret
checks and reads exact bytes through the active terminal backend. Projection is
not a full read and must never establish a whole-file write baseline.
"""
from __future__ import annotations

import json
import re
import tomllib
from pathlib import PurePath

from agent.redact import is_secret_field_name, redact_sensitive_text

MAX_INPUT_BYTES = 65536
MAX_OUTPUT_CHARS = 12000
MAX_REQUESTS = 8
MAX_FIELDS = 24
MAX_PATH_LENGTH = 512
MAX_FIELD_LENGTH = 256
MAX_DEPTH = 32
FORMATS = {".json", ".yaml", ".yml", ".toml"}
_MISSING = object()


def compact_json(value):
    return json.dumps(value, ensure_ascii=True, separators=(",", ":"), allow_nan=False)


def _canonical_pointer(field):
    # Simple top-level identifiers are an unambiguous shorthand. Do not
    # interpret dotted/slashed paths or malformed pointer escapes as keys.
    if isinstance(field, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_-]*", field):
        return "/" + field
    return field


def validate_request(path, fields):
    """Validate the entire requested shape before any backend access."""
    if not isinstance(path, str) or not path.strip() or len(path) > MAX_PATH_LENGTH or "\0" in path:
        raise ValueError("Structured read requires a nonempty path (at most 512 characters)")
    if PurePath(path).suffix.lower() not in FORMATS:
        raise ValueError("Field selection supports .json, .yaml, .yml and .toml only")
    if not isinstance(fields, list) or not 1 <= len(fields) <= MAX_FIELDS:
        raise ValueError("fields must contain 1–24 nonempty JSON pointers")
    canonical = [_canonical_pointer(field) for field in fields]
    for field in canonical:
        if (not isinstance(field, str) or not field.startswith("/")
                or len(field) > MAX_FIELD_LENGTH or "\0" in field
                or field.count("/") > MAX_DEPTH or re.search(r"~(?![01])", field)):
            raise ValueError("Use a top-level identifier (name) or JSON pointer (/dependencies/@org~1pkg); no root or dotted paths")
    if len(set(canonical)) != len(canonical):
        raise ValueError("Duplicate field selectors are not allowed")
    return canonical


def _unique_pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate mapping key")
        result[key] = value
    return result


def _invalid_constant(_):
    raise ValueError("Non-finite JSON number")


def _parse(data: bytes, suffix: str):
    text = data.decode("utf-8-sig", errors="strict")
    if suffix == ".json":
        return json.loads(text, object_pairs_hook=_unique_pairs, parse_constant=_invalid_constant)
    if suffix == ".toml":
        return tomllib.loads(text)
    # Safe YAML 1.2 parser, with explicit rejection of aliases/anchors/merge
    # expansion and excessive nesting before constructing any objects.
    # A rejected document is not evidence that a selected field is missing.
    from ruamel.yaml import YAML
    from ruamel.yaml.events import AliasEvent, CollectionEndEvent, CollectionStartEvent

    parser = YAML(typ="safe", pure=True)
    parser.allow_duplicate_keys = False
    depth = 0
    for event in parser.parse(text):
        if isinstance(event, AliasEvent) or getattr(event, "anchor", None):
            raise ValueError("YAML anchors/aliases are not supported by bounded projection")
        if isinstance(event, CollectionStartEvent):
            depth += 1
            if depth > MAX_DEPTH:
                raise ValueError("YAML nesting exceeds projection limit")
        elif isinstance(event, CollectionEndEvent):
            depth -= 1
    return parser.load(text)


def _pointer_parts(pointer: str) -> list[str]:
    return [part.replace("~1", "/").replace("~0", "~") for part in pointer[1:].split("/")]


def _select(value, parts):
    for part in parts:
        if isinstance(value, dict):
            if any(not isinstance(key, str) for key in value):
                raise ValueError("Mapping has non-string keys")
            value = value.get(part, _MISSING)
        elif isinstance(value, list):
            # RFC 6901 array indices have no leading zero, '+' or '-'.
            if not re.fullmatch(r"0|[1-9][0-9]*", part) or len(part) > 10:
                return _MISSING
            index = int(part)
            value = value[index] if index < len(value) else _MISSING
        else:
            return _MISSING
        if value is _MISSING:
            break
    return value


def _scrub_text(value: str) -> str:
    # Field selection can remove the assignment context that normal file-read
    # redaction relies on. Apply the structured key policy below as well.
    return redact_sensitive_text(value, file_read=True, secret_file=True)


def _redact(value, depth=0):
    """Redact selected values without losing key context or coercing types."""
    if depth > MAX_DEPTH:
        raise ValueError("Selected value nesting exceeds projection limit")
    if isinstance(value, str):
        return _scrub_text(value)
    if value is None or type(value) in (bool, int, float):
        return value
    if isinstance(value, list):
        return [_redact(v, depth + 1) for v in value]
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("Selected value has non-string mapping keys")
            safe_key = _scrub_text(key)
            if safe_key in result:
                raise ValueError("Selected value has colliding redacted keys")
            result[safe_key] = ("«redacted:credential»" if item is not None and is_secret_field_name(key)
                                else _redact(item, depth + 1))
        return result
    # YAML/TOML dates, sets, bytes etc. are not JSON values. Do not silently
    # stringify or convert them into a misleading representation.
    raise ValueError("Selected value is not JSON-compatible; use ordinary read_file")


def project(data: bytes, path: str, fields: list[str], budget: int) -> dict:
    fields = validate_request(path, fields)
    if len(data) > MAX_INPUT_BYTES:
        return {"error": "Structured file exceeds input byte limit"}
    try:
        document = _parse(data, PurePath(path).suffix.lower())
    except Exception:
        # Parser diagnostics can quote arbitrary source bytes, including secrets.
        return {"error": "Invalid or unsupported structured document; use ordinary read_file"}
    result = {"fields": {}, "missing": [], "complete": True}
    for pointer in fields:
        parts = _pointer_parts(pointer)
        safe_pointer = _scrub_text(pointer)
        if safe_pointer != pointer:
            # A credential embedded in a selector/key is not safe to echo.
            return {"error": "A field selector contains sensitive text"}
        try:
            value = _select(document, parts)
        except ValueError:
            result.setdefault("errors", {})[pointer] = "Mapping has non-string keys; use ordinary read_file"
            result["complete"] = False
            continue
        if value is _MISSING:
            result["missing"].append(pointer)
        else:
            try:
                selected = ("«redacted:credential»" if value is not None and any(
                    is_secret_field_name(part) for part in parts) else _redact(value))
                compact_json(selected)  # Reject non-finite numbers and non-JSON values.
                if selected != value:
                    result["redacted"] = True
                result["fields"][pointer] = selected
            except (ValueError, TypeError, RecursionError, OverflowError):
                result.setdefault("errors", {})[pointer] = "Unsupported selected value; use ordinary read_file"
                result["complete"] = False
    # A credential-shaped key is always scrubbed, even with text masking off;
    # normal raw-file reading remains available subject to existing guards.
    if len(compact_json(result)) > budget:
        return {"error": "Projection exceeds output budget; request fewer or narrower fields"}
    return result

