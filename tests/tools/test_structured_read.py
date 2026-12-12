"""Native structured reads: bounded evidence, not whole-file write authority."""
import base64
import json
import os
import subprocess
from unittest.mock import patch

import pytest

from tools.file_operations import ExecuteResult, ShellFileOperations
from tools.file_structured_read import MAX_INPUT_BYTES, project
from tools.file_tools import _handle_read_file, read_file_tool
from tools.file_tools_read_tracking import _read_tracker


class Backend:
    """A shell-backed (non-host) environment; run the real POSIX byte transport."""
    def __init__(self, cwd):
        self.cwd = str(cwd)
        self.calls = []

    def execute(self, command, cwd=None, **kwargs):
        self.calls.append(command)
        proc = subprocess.run(["bash", "-c", command], cwd=cwd or self.cwd,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=5)
        return {"output": proc.stdout.decode("utf-8", "replace"),
                "returncode": proc.returncode}


@pytest.fixture
def ops(tmp_path):
    backend = Backend(tmp_path)
    return ShellFileOperations(backend), backend


def test_exact_pointer_types_missing_and_escapes():
    source = b'{"a":null,"n":0,"b":false,"arr":[1,2],"@org/pkg":{"a~b":"x"},"unused":"NOPE"}'
    r = project(source, "m.json", ["/a", "/n", "/b", "/arr/1", "/arr/01",
                                   "/@org~1pkg/a~0b", "/absent"], 2000)
    assert r == {"fields": {"/a": None, "/n": 0, "/b": False, "/arr/1": 2,
                             "/@org~1pkg/a~0b": "x"},
                 "missing": ["/arr/01", "/absent"], "complete": True}
    assert "NOPE" not in json.dumps(r)


@pytest.mark.parametrize("filename,source,fields,expected", [
    ("workspace.yaml", b"packages:\n  - packages/*\n  - examples/*\n", ["/packages"],
     {"/packages": ["packages/*", "examples/*"]}),
    ("pyproject.toml", b'[project]\nname="demo"\n[project.optional-dependencies]\ntest=["pytest"]\n',
     ["/project/name", "/project/optional-dependencies/test"],
     {"/project/name": "demo", "/project/optional-dependencies/test": ["pytest"]}),
])
def test_other_structured_formats(filename, source, fields, expected):
    assert project(source, filename, fields, 2000)["fields"] == expected


@pytest.mark.parametrize("filename,raw", [
    ("m.json", b'{"x":1,"x":2}'),
    ("m.json", b'{"x":NaN}'),
    ("m.json", b'{"x":'),
    ("m.json", b'{"x":"\xff"}'),
    ("m.yaml", b"x: 1\nx: 2\n"),
    ("m.yaml", b"x: &a [1, *a]\n"),
    ("m.yaml", b"x: 1\n---\nx: 2\n"),
    ("m.yaml", b"x: !unsafe a\n"),
    ("m.toml", b"x = 1\nx = 2\n"),
])
def test_invalid_or_ambiguous_documents_are_not_negative_evidence(filename, raw):
    r = project(raw, filename, ["/absent"], 2000)
    assert "error" in r and "missing" not in r


def test_credential_fields_redacted_before_pointer_extraction():
    source = b'{"api_key":"opaque-example","credentials":{"inner":"opaque2"},"config":{"password":"opaque3","safe":1}}'
    r = project(source, "m.json", ["/api_key", "/credentials/inner", "/config"], 2000)
    dumped = json.dumps(r)
    assert "opaque-example" not in dumped and "opaque2" not in dumped and "opaque3" not in dumped
    assert r["fields"]["/config"]["safe"] == 1 and r["redacted"] is True


def test_budget_does_not_return_partial_value_or_false_missing():
    raw = json.dumps({"long": "z"*1000}).encode()
    assert "error" in project(raw, "x.json", ["/long"], 200)
    assert "error" in project(b" "* (MAX_INPUT_BYTES + 1), "x.json", ["/x"], 200)


def test_real_shell_backend_and_batch(tmp_path, ops, monkeypatch):
    fileops, backend = ops
    (tmp_path / "a.json").write_text(json.dumps({"name": "a", "deps": {"b": "1"}, "huge": "X"*5000}))
    (tmp_path / "b.json").write_text('{"name":"b","peer":{"a":null}}')
    monkeypatch.setattr("tools.file_tools._get_file_ops", lambda _: fileops)
    req = {"reads": [
        {"path": "a.json", "fields": ["name", "/deps/b"]},
        {"path": "b.json", "fields": ["/name", "/peer/a", "/absent"]},
    ]}
    r = json.loads(_handle_read_file(req, task_id="structured-batch"))
    assert r["complete"] is True
    assert r["results"][0]["fields"] == {"/name": "a", "/deps/b": "1"}
    assert r["results"][1]["fields"] == {"/name": "b", "/peer/a": None}
    assert r["results"][1]["missing"] == ["/absent"]
    assert len(json.dumps(r)) < 500 and "XXXXX" not in json.dumps(r)
    assert len(backend.calls) == 4  # bounded probe + fenced read per file
    assert not _read_tracker.get("structured-batch", {}).get("full_write_baselines")


def test_local_projection_never_marks_whole_file_read(tmp_path, ops, monkeypatch):
    fileops, backend = ops
    monkeypatch.setattr(fileops, "_native_read_enabled", lambda: True)
    monkeypatch.setattr("tools.file_tools._get_file_ops", lambda _: fileops)
    monkeypatch.setattr("tools.file_tools._file_ops_uses_host_paths", lambda _: True)
    path = tmp_path / "m.json"
    path.write_text('{"name":"a","secret":"other"}')
    r = json.loads(read_file_tool(str(path), fields=["/name"], task_id="projection-local"))
    assert r["fields"] == {"/name": "a"} and not backend.calls
    assert not _read_tracker.get("projection-local", {}).get("full_write_baselines")
    # Full read afterward must not be dedup-suppressed by the projection.
    r = json.loads(read_file_tool(str(path), task_id="projection-local"))
    assert r.get("content") and not r.get("dedup")


def test_batch_validation_happens_before_any_io():
    with patch("tools.file_tools._get_file_ops") as get_ops:
        for args in (
            {"reads": [{"path":"a.json","fields":["/name"]}, {"path":"b.json","fields":["bad.path"]}]},
            {"reads": [{"path":"a.json","fields":["/name"]}], "path":"b.json"},
            {"path":"a.json","fields":None},
            {"path":"a.json","fields":["/name"],"offset":2},
            {"path":"a.json","fields":["/~2"]},
            {"path":"a.json","fields":["/x","/x"]},
            {"path":"a.json","fields":["x","/x"]},
            {"reads": [{"path":"a.json","fields":["/x"]}]*9},
        ):
            assert "error" in json.loads(_handle_read_file(args))
        get_ops.assert_not_called()


def test_native_and_remote_guards_and_size(tmp_path, ops, monkeypatch):
    fileops, backend = ops
    monkeypatch.setattr("tools.file_tools._get_file_ops", lambda _: fileops)
    (tmp_path / "large.json").write_bytes(b" "* (MAX_INPUT_BYTES + 1))
    r = json.loads(read_file_tool("large.json", fields=["/name"], task_id="large"))
    assert "error" in r and len(backend.calls) == 1
    backend.calls.clear()
    r = json.loads(read_file_tool("absent.json", fields=["/name"], task_id="missing"))
    assert "error" in r and "missing" not in r and len(backend.calls) == 1
    backend.calls.clear()
    fifo = tmp_path / "fifo.json"
    os.mkfifo(fifo)
    assert "error" in json.loads(read_file_tool("fifo.json", fields=["/name"], task_id="fifo"))
    assert len(backend.calls) == 1  # no file content read on a FIFO
    backend.calls.clear()
    with patch("tools.file_tools.get_read_block_error", return_value="denied"):
        r = json.loads(read_file_tool("a.json", fields=["/name"], task_id="denied"))
    assert "denied" in r["error"] and not backend.calls


def test_remote_truncation_and_growth_fail_closed(ops, monkeypatch):
    fileops, _ = ops
    monkeypatch.setattr(fileops, "_probe_regular_file", lambda path: (10, "ok"))
    reply = ExecuteResult(stdout="", exit_code=0)
    monkeypatch.setattr(fileops, "_fenced_read", lambda *args: ([base64.b64encode(b"123").decode(), "10"], 0, reply))
    assert fileops.read_bounded_bytes("m.json", 10).error
    monkeypatch.setattr(fileops, "_fenced_read", lambda *args: ([base64.b64encode(b"12345678901").decode(), "11"], 0, reply))
    assert fileops.read_bounded_bytes("m.json", 10).error


def test_batch_output_budget_has_explicit_continuation(tmp_path, ops, monkeypatch):
    fileops, _ = ops
    monkeypatch.setattr("tools.file_tools._get_file_ops", lambda _: fileops)
    monkeypatch.setattr("tools.file_tools._get_max_read_chars", lambda: 550)
    for name in ("a.json", "b.json"):
        (tmp_path / name).write_text(json.dumps({"value": "a"*300}))
    r = json.loads(_handle_read_file({"reads": [
        {"path":"a.json","fields":["/value"]}, {"path":"b.json","fields":["/value"]},
    ]}, task_id="bounded-batch"))
    assert len(r["results"]) == 1 and r["next_index"] == 1 and r["complete"] is False
    assert len(json.dumps(r, separators=(",",":"))) <= 550



def test_yaml_non_string_mapping_keys_are_not_reported_missing():
    r = project(b"123: value\n", "m.yaml", ["/123"], 2000)
    assert r["complete"] is False and r["errors"] and not r["missing"]


def test_top_level_shorthand_canonicalizes_without_guessing_nested_paths():
    data = b'{"name":"demo","dependencies":{"@org/pkg":"1"},"missing":null}'
    result = project(data, "m.json", ["name", "/dependencies/@org~1pkg", "missing", "absent"], 1000)
    assert result == {"fields": {"/name": "demo", "/dependencies/@org~1pkg": "1", "/missing": None},
                      "missing": ["/absent"], "complete": True}
    for selectors in (["name", "/name"], ["dependencies.foo"], ["dependencies/foo"], ["/~2"]):
        with pytest.raises(ValueError):
            project(data, "m.json", selectors, 1000)
