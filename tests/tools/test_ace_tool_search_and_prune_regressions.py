"""Regressions for eager MCP bridge recovery under auto mode, scope parity, and prune order."""
import json
import unittest
from unittest.mock import patch

from agent.context_compressor import ContextCompressor
from tools.tool_search import (
    ToolSearchConfig,
    resolve_underlying_call,
    scoped_bridge_names,
    scoped_deferrable_names,
)


def _make_config(
    *,
    enabled: str,
    eager_tools: frozenset[str],
    defer_tools: frozenset[str],
) -> ToolSearchConfig:
    return ToolSearchConfig(
        enabled=enabled,
        threshold_pct=10.0,
        search_default_limit=5,
        max_search_limit=15,
        eager_tools=eager_tools,
        defer_tools=defer_tools,
    )


class TestAceToolSearchAndPruneRegressions(unittest.TestCase):
    def test_eager_mcp_recovery_works_in_auto_mode_via_default_and_explicit_config(self) -> None:
        cfg = _make_config(
            enabled="auto",
            eager_tools=frozenset({"mcp__codegraph__codegraph_explore"}),
            defer_tools=frozenset({"mcp__other__slow"}),
        )
        tool_defs = [
            {"type": "function", "function": {"name": "mcp__codegraph__codegraph_explore"}},
            {"type": "function", "function": {"name": "mcp__other__slow"}},
        ]
        # Default load_config_readonly() path
        with (
            patch("tools.tool_search.load_config_readonly", return_value=cfg),
            patch("tools.tool_search._registry_toolset", return_value="mcp-codegraph"),
        ):
            self.assertIn("mcp__codegraph__codegraph_explore", scoped_bridge_names(tool_defs))
            name, args, err = resolve_underlying_call(
                {"name": "mcp__codegraph__codegraph_explore", "arguments": {"query": "router"}},
                session_tool_names=(n for n in ("mcp__codegraph__codegraph_explore", "mcp__other__slow")),
            )
            self.assertEqual((name, args, err), ("mcp__codegraph__codegraph_explore", {"query": "router"}, None))

        # Explicit config parameter path (no disk/global config lookup)
        with (
            patch("tools.tool_search.load_config_readonly", side_effect=AssertionError("should not read disk config")),
            patch("tools.tool_search._registry_toolset", return_value="mcp-codegraph"),
        ):
            self.assertIn("mcp__other__slow", scoped_deferrable_names(tool_defs, config=cfg))
            self.assertIn("mcp__codegraph__codegraph_explore", scoped_bridge_names(tool_defs, config=cfg))
            name, args, err = resolve_underlying_call(
                {"name": "mcp__codegraph__codegraph_explore", "arguments": {"query": "router"}},
                session_tool_names={"mcp__codegraph__codegraph_explore", "mcp__other__slow"},
                config=cfg,
            )
            self.assertEqual((name, args, err), ("mcp__codegraph__codegraph_explore", {"query": "router"}, None))

        # Disabled ("off") must still refuse eager MCP recovery
        off_cfg = _make_config(
            enabled="off",
            eager_tools=frozenset({"mcp__codegraph__codegraph_explore"}),
            defer_tools=frozenset({"mcp__other__slow"}),
        )
        with patch("tools.tool_search._registry_toolset", return_value="mcp-codegraph"):
            self.assertNotIn("mcp__codegraph__codegraph_explore", scoped_bridge_names(tool_defs, config=off_cfg))
            name, _, err = resolve_underlying_call(
                {"name": "mcp__codegraph__codegraph_explore", "arguments": {"query": "router"}},
                session_tool_names={"mcp__codegraph__codegraph_explore", "mcp__other__slow"},
                config=off_cfg,
            )
            self.assertIsNone(name)
            self.assertIsNotNone(err)

    def test_resolve_underlying_call_matches_scoped_bridge_names_when_deferred_is_empty(self) -> None:
        cfg = _make_config(
            enabled="on",
            eager_tools=frozenset({"mcp__codegraph__codegraph_explore"}),
            defer_tools=frozenset(),
        )
        tool_defs = [{"type": "function", "function": {"name": "mcp__codegraph__codegraph_explore"}}]
        with (
            patch("tools.tool_search.load_config_readonly", return_value=cfg),
            patch("tools.tool_search._registry_toolset", return_value="mcp-codegraph"),
        ):
            self.assertEqual(scoped_bridge_names(tool_defs), frozenset())
            name, _, err = resolve_underlying_call(
                {"name": "mcp__codegraph__codegraph_explore", "arguments": {}},
                session_tool_names={"mcp__codegraph__codegraph_explore"},
            )
            self.assertIsNone(name)
            self.assertIsNotNone(err)

    def test_pressure_demotion_runs_before_dedupe_avoiding_dangling_backreference(self) -> None:
        with patch("agent.context_compressor.get_model_context_length", return_value=100000):
            compressor = ContextCompressor(
                model="test/model",
                quiet_mode=True,
                protect_first_n=1,
                protect_last_n=2,
                config_context_length=100000,
            )
        # Two identical large tool outputs inside the protected tail that together and individually
        # exceed the tail soft ceiling, forcing Pass 4 pressure demotion of both results.
        body = "unique-source-evidence: line 17 is the binding;\n" * 600
        messages = [
            {"role": "user", "content": "investigate"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": body},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "c2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})}}
                ],
            },
            {"role": "tool", "tool_call_id": "c2", "content": body},
            {"role": "assistant", "content": "done"},
        ]
        pruned_msgs, pruned_count = compressor._prune_old_tool_results(
            messages,
            protect_tail_count=6,
            protect_tail_tokens=4000,
            min_prune_chars=500,
        )
        self.assertGreaterEqual(pruned_count, 2)
        c1_content = pruned_msgs[2]["content"]
        c2_content = pruned_msgs[4]["content"]
        self.assertFalse(c1_content.startswith("[Duplicate tool output"))
        self.assertFalse(c2_content.startswith("[Duplicate tool output"))
        self.assertIn("a.py", c1_content)
        self.assertIn("b.py", c2_content)


if __name__ == "__main__":
    unittest.main()
