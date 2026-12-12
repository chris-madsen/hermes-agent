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



def projection(path, fields, missing=()):
    return {"path":path,"projection":True,"fields":fields,"missing":list(missing),"complete":True}


def test_fresh_projection_subset_from_batch_retains_exact_prior_evidence():
    path = "/repo/manifest.json"
    value = {"pkg": "abc"*300}
    full = projection(path, {"/name":"app","/deps":value,"/nil":None}, ["/optional"])
    batch = json.dumps({"results":[full],"complete":True})
    smaller = json.dumps(projection(path, {"/deps":value}, ["/optional"]))
    source = pair(1, batch, {"reads":[{"path":path,"fields":["name","deps","nil","optional"]}]}) + pair(2, smaller, {"path":path,"fields":["/deps","optional"]})
    wire = copy.deepcopy(source)
    reference_duplicate_file_results(wire)
    r = json.loads(wire[3]["content"])
    assert r["status"] == "unchanged_projection" and r["complete"] is True
    assert r["projections"] == [{"path":path,"fields":["/deps","/optional"],"same_projection_as":"call_1"}]
    assert wire[1] == source[1] and source[3]["content"] == smaller
    fresh = copy.deepcopy(source[2:]); reference_duplicate_file_results(fresh)
    assert fresh == source[2:]


def test_projection_never_references_changed_or_incomplete_or_unbound_values():
    path = "/repo/manifest.json"
    long = "x"*900
    first = projection(path, {"/deps":[long,1],"/nil":None}, ["/missing"])
    a = {"path":path,"fields":["deps","nil","missing"]}
    for second, args in (
        (projection(path,{"/deps":[long,True]}),{"path":path,"fields":["deps"]}),
        (projection(path,{"/deps":[long,1],"/missing":None}),{"path":path,"fields":["deps","missing"]}),
        ({**projection(path,{"/deps":[long,1]}),"redacted":True},{"path":path,"fields":["deps"]}),
        ({**projection(path,{"/deps":[long,1]}),"complete":False},{"path":path,"fields":["deps"]}),
        (projection(path,{"/deps":[long,1]}),{"path":"manifest.json","fields":["deps"]}),
        (projection(path,{"/deps":[long,1]}),{"path":path,"fields":["deps","extra"]}),
        (projection(path,{"/deps":[long,1]}),{"path":path,"fields":["deps","/deps"]}),
    ):
        source = pair(1,json.dumps(first),a)+pair(2,json.dumps(second),args)
        wire = copy.deepcopy(source); reference_duplicate_file_results(wire)
        assert wire == source


def test_projection_references_do_not_chain_and_mixed_batch_stays_full():
    path = "/repo/a.json"; other = "/repo/b.json"; long = "x"*800
    full = json.dumps(projection(path,{"/a":long,"/b":long}))
    single = json.dumps(projection(path,{"/a":long}))
    args = {"path":path,"fields":["a"]}
    source = pair(1,full,{"path":path,"fields":["a","b"]})+pair(2,single,args)+pair(3,single,args)
    mixed = json.dumps({"results":[projection(path,{"/a":long}),projection(other,{"/a":long})],"complete":True})
    source += pair(4,mixed,{"reads":[args,{"path":other,"fields":["a"]}]})
    reference_duplicate_file_results(source)
    assert json.loads(source[3]["content"])["projections"][0]["same_projection_as"] == "call_1"
    assert json.loads(source[5]["content"])["projections"][0]["same_projection_as"] == "call_1"
    assert source[7]["content"] == mixed
