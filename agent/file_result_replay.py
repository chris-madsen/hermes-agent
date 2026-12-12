"""Lossless duplicate-file-evidence references on the provider wire copy.

Only successful, complete identical read/search results or freshly verified
subsets of structured projections can be referenced. Keep full prior bodies;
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


def _projection_rows(body, args):
    """Strict complete projection shapes, with canonical selectors and exact paths.

    Compare real re-read values, not timestamps, guessed source freshness or
    an ancestor JSON object. No relative paths (the cwd may have changed).
    """
    from tools.file_structured_read import validate_request

    try:
        value = json.loads(body)
        if not isinstance(value, dict):
            return []
        if "reads" in args:
            requests = args["reads"]
            if set(value) != {"results", "complete"} or value["complete"] is not True:
                return []
            rows = value["results"]
            if not isinstance(requests, list) or not isinstance(rows, list) or len(requests) != len(rows):
                return []
        else:
            requests, rows = [args], [value]
        result = []
        for request, row in zip(requests, rows):
            if (not isinstance(request, dict) or not isinstance(row, dict)
                    or set(row) != {"path", "projection", "fields", "missing", "complete"}
                    or row["projection"] is not True or row["complete"] is not True):
                return []
            path = request.get("path")
            if not isinstance(path, str) or not path.startswith("/") or row["path"] != path:
                return []
            selectors = set(validate_request(path, request.get("fields")))
            fields, missing = row["fields"], row["missing"]
            if (not isinstance(fields, dict) or not isinstance(missing, list)
                    or len(set(missing)) != len(missing) or set(fields) & set(missing)
                    or set(fields) | set(missing) != selectors):
                return []
            # Canonical serialization distinguishes bool/int, null/missing,
            # changed nested objects and arrays; no approximate equality.
            entries = {k: ("value", json.dumps(v, sort_keys=True, separators=(",", ":"), allow_nan=False))
                       for k, v in fields.items()}
            entries.update({k: ("missing", "") for k in missing})
            result.append((path, entries))
        return result
    except (TypeError, ValueError, RecursionError):
        return []


def _reference_projection(body, args, full_projections):
    rows = _projection_rows(body, args)
    if not rows:
        return None, rows
    references = []
    for path, entries in rows:
        earlier = next((call_id for call_id, previous in full_projections.get(path, ())
                        if all(previous.get(field) == value for field, value in entries.items())), None)
        if earlier is None:
            return None, rows
        references.append({"path": path, "fields": sorted(entries), "same_projection_as": earlier})
    ref = json.dumps({"status": "unchanged_projection", "complete": True,
                      "projections": references,
                      "message": "Fresh reads verified these exact fields and missing markers match the referenced earlier full results; reuse those values."},
                     separators=(",", ":"))
    return (ref if len(ref) < len(body) else None), rows


def reference_duplicate_file_results(messages):
    """Mutate ONLY a disposable provider copy; never use persistent caches.

    A later duplicate still has its own tool response and its own call ID.
    No guess based on mtime, query overlap, similar text or cached misses.
    Keep the earliest full body so existing request prefixes stay stable.
    """
    calls = {}
    seen = {}
    full_projections = {}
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
        # Small full projections can be useful evidence for a later batch;
        # never treat a reference stub as a full body.
        if key[0] == "read_file" and isinstance(body, str):
            ref, rows = _reference_projection(body, json.loads(key[1]), full_projections)
            if ref is not None:
                message["content"] = ref
                continue
        else:
            rows = []
        if not _complete_evidence(key[0], body):
            for path, entries in rows:
                full_projections.setdefault(path, []).append((call_id, entries))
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
                continue
        for path, entries in rows:
            full_projections.setdefault(path, []).append((call_id, entries))

