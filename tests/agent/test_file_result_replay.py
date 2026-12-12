"""Provider-side dedup preserves the first complete result and all call IDs."""
import copy
import json

from agent.file_result_replay import reference_duplicate_file_results


def pair(i, body, args=None, name="read_file"):
    call_id = f"call_{i}"
    return [
        {"role": "assistant", "tool_calls": [{"id": call_id, "function": {
            "name": name, "arguments": json.dumps(args or {"path": "fixture.py"})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": body},
    ]


def body(**overrides):
    return json.dumps({"content": "1|"+"example "*100, "total_lines": 1,
                       "file_size": 800, "truncated": False, **overrides})


def test_exact_repeat_preserves_first_body_and_call_ids():
    source = pair(1, body()) + pair(2, body()) + pair(3, body())
    wire = copy.deepcopy(source)
    reference_duplicate_file_results(wire)
    assert wire[1] == source[1]
    assert [m["tool_call_id"] for m in wire if m["role"] == "tool"] == ["call_1", "call_2", "call_3"]
    assert json.loads(wire[3]["content"])["same_result_as"] == "call_1"
    assert json.loads(wire[5]["content"])["same_result_as"] == "call_1"
    assert source[3]["content"] == body()
    # Compaction may remove the original first call. Build from the untouched
    # surviving canonical rows and keep the next full body, never its old stub.
    fresh = copy.deepcopy(source[2:])
    reference_duplicate_file_results(fresh)
    assert fresh[1]["content"] == body()
    assert json.loads(fresh[3]["content"])["same_result_as"] == "call_2"


def test_different_requests_content_errors_and_partial_not_deduped():
    for source in (
        pair(1, body()) + pair(2, body(), {"path": "different.py"}),
        pair(1, body()) + pair(2, body(content="2|"+"changed "*100)),
        pair(1, body(truncated=True)) + pair(2, body(truncated=True)),
        pair(1, body(error="read failed")) + pair(2, body(error="read failed")),
        pair(1, body(redacted=True)) + pair(2, body(redacted=True)),
        pair(1, body(), name="terminal") + pair(2, body(), name="terminal"),
        pair(1, body(), name="skill_view") + pair(2, body(), name="skill_view"),
    ):
        wire = copy.deepcopy(source)
        reference_duplicate_file_results(wire)
        assert wire == source


def test_search_duplicate_and_batch_projection():
    search = json.dumps({"total_count": 10, "matches_text": "src/file.py: abc\n"*40})
    p = pair(1, search, {"pattern":"abc"}, name="search_files") + pair(2, search, {"pattern":"abc"}, name="search_files")
    reference_duplicate_file_results(p)
    assert json.loads(p[3]["content"])["same_result_as"] == "call_1"
    result = json.dumps({"results":[{"projection":True,"path":"x.json","fields":{"/values":["abc"*200]},"missing":[],"complete":True}],"complete":True})
    p = pair(1, result) + pair(2, result)
    reference_duplicate_file_results(p)
    assert json.loads(p[3]["content"])["same_result_as"] == "call_1"

