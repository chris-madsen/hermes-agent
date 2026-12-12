"""Lossless duplicate-file-evidence references on the provider wire copy.

Only a successful, complete, byte-identical result of the same read/search
request can be referenced. Keep the first body in the actual replay list;
recompute on every request, so compaction never leaves a dangling reference.
The canonical transcript, result bodies, tool arguments and IDs remain intact.
"""
import json

_MIN_BODY_CHARS = 512
_FILE_TOOLS = {"read_file", "search_files"}


def _complete_evidence(name, body):
    if not isinstance(body, str) or len(body) < _MIN_BODY_CHARS:
        return False
    try:
        value = json.loads(body)
    except (ValueError, RecursionError):
        return False
    if not isinstance(value, dict) or any(value.get(key) for key in (
            "error", "truncated", "truncated_lines", "next_offset", "next_index",
            "dedup", "_omitted", "_warning", "warning", "is_binary", "is_image",
            "base64_content", "errors", "persisted_path", "redacted")):
        return False
    if name == "search_files":
        return type(value.get("total_count")) is int and value["total_count"] > 0 and any(
            key in value for key in ("matches", "matches_text", "files", "counts"))
    if value.get("projection") is True:
        return value.get("complete") is True and isinstance(value.get("fields"), dict)
    if "results" in value:
        rows = value["results"]
        return value.get("complete") is True and isinstance(rows, list) and bool(rows) and all(
            isinstance(row, dict) and row.get("projection") is True
            and row.get("complete") is True and not any(
                row.get(k) for k in ("error", "errors", "redacted"))
            for row in rows)
    return (isinstance(value.get("content"), str) and bool(value["content"])
            and type(value.get("total_lines")) is int and value["total_lines"] > 0)


def reference_duplicate_file_results(messages):
    """Mutate ONLY a disposable provider copy; never use persistent caches.

    A later duplicate still has its own tool response and its own call ID.
    No guess based on mtime, query overlap, similar text or cached misses.
    Keep the earliest full body so existing request prefixes stay stable.
    """
    calls = {}
    seen = {}
    for message in messages:
        role = message.get("role")
        if role == "assistant":
            for call in message.get("tool_calls") or ():
                if not isinstance(call, dict):
                    continue
                call_id = call.get("id")
                fn = call.get("function")
                if not isinstance(call_id, str) or not isinstance(fn, dict):
                    continue
                name = fn.get("name")
                if name not in _FILE_TOOLS:
                    continue
                args = fn.get("arguments")
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                    if not isinstance(args, dict):
                        continue
                    key = (name, json.dumps(args, sort_keys=True, separators=(",", ":"), allow_nan=False))
                except (TypeError, ValueError, RecursionError):
                    continue
                calls[call_id] = key
            continue
        if role != "tool":
            continue
        call_id = message.get("tool_call_id")
        key = calls.get(call_id) if isinstance(call_id, str) else None
        if key is None:
            continue
        body = message.get("content")
        if not _complete_evidence(key[0], body):
            continue
        identity = (*key, body)
        first = seen.get(identity)
        if first is None:
            seen[identity] = call_id
        elif first != call_id:
            reference = json.dumps({
                "status": "unchanged",
                "same_result_as": first,
                "message": "This completed read returned exactly the same result as the earlier full tool response in this context. Reuse that evidence.",
            }, separators=(",", ":"))
            if len(reference) < len(body):
                message["content"] = reference

