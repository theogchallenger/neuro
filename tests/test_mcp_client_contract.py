"""The client-facing contract: protocol negotiation, version reporting, tool errors.

These are the four things a real MCP client noticed in v0.3.0: a 2024 protocol
revision, a hardcoded server version, and a deliberate refusal (neuro_reset
without confirm) arriving as a JSON-RPC error rather than a tool result.

Plain unittest: the repository runs `python3 -m unittest discover -s tests`.
"""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import _SUPPORTED_PROTOCOLS, _package_version


class ClientContractTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = str(Path(self._tmp.name) / "neuro.db")
        self.env = os.environ.copy()
        self.env["NEURO_STORE_PATH"] = self.store

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def run_rpc(self, requests):
        proc = subprocess.Popen(
            [sys.executable, "-m", "brain_memory.mcp_server"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, env=self.env,
        )
        out, err = proc.communicate("\n".join(json.dumps(r) for r in requests) + "\n", timeout=30)
        self.assertEqual(proc.returncode, 0, msg=err)
        return [json.loads(line) for line in out.strip().splitlines() if line.strip()]

    # --- protocol negotiation -------------------------------------------

    def test_initialize_echoes_a_supported_requested_version(self) -> None:
        resps = self.run_rpc([{
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2025-06-18"},
        }])
        self.assertEqual(resps[0]["result"]["protocolVersion"], "2025-06-18")

    def test_initialize_answers_a_newer_version_with_the_newest_supported(self) -> None:
        resps = self.run_rpc([{
            "jsonrpc": "2.0", "id": 1, "method": "initialize",
            "params": {"protocolVersion": "2099-01-01"},
        }])
        self.assertEqual(resps[0]["result"]["protocolVersion"], _SUPPORTED_PROTOCOLS[-1])

    def test_initialize_without_a_version_returns_a_supported_one(self) -> None:
        resps = self.run_rpc([{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}])
        self.assertIn(resps[0]["result"]["protocolVersion"], _SUPPORTED_PROTOCOLS)

    # --- version reporting ----------------------------------------------

    def test_server_version_comes_from_package_metadata(self) -> None:
        resps = self.run_rpc([{"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}])
        reported = resps[0]["result"]["serverInfo"]["version"]
        self.assertEqual(reported, _package_version())
        # And that helper reads the installed distribution, not a literal in the source.
        from importlib.metadata import version as dist_version

        self.assertEqual(_package_version(), dist_version("neuro-agent-memory"))

    # --- tool listing ----------------------------------------------------

    def test_four_tools_are_exposed(self) -> None:
        resps = self.run_rpc([{"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}])
        names = [t["name"] for t in resps[0]["result"]["tools"]]
        self.assertEqual(names, ["neuro_remember", "neuro_recall", "neuro_stats", "neuro_reset"])

    # --- error shapes ----------------------------------------------------

    def test_tool_refusal_is_a_tool_error_not_a_protocol_error(self) -> None:
        resps = self.run_rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "neuro_reset", "arguments": {"confirm": False}}},
        ])
        self.assertNotIn("error", resps[1])
        self.assertTrue(resps[1]["result"]["isError"])
        self.assertIn("confirm", resps[1]["result"]["content"][0]["text"])

    def test_successful_tool_call_is_not_an_error(self) -> None:
        resps = self.run_rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "neuro_remember", "arguments": {"text": "Atul lives in Delhi"}}},
        ])
        self.assertFalse(resps[1]["result"]["isError"])

    def test_unknown_tool_stays_a_protocol_error(self) -> None:
        resps = self.run_rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "neuro_does_not_exist", "arguments": {}}},
        ])
        self.assertIn("error", resps[1])

    def test_malformed_top_k_stays_a_protocol_error(self) -> None:
        resps = self.run_rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call",
             "params": {"name": "neuro_recall", "arguments": {"query": "x", "top_k": "many"}}},
        ])
        self.assertIn("error", resps[1])


if __name__ == "__main__":
    unittest.main()
