"""Regression tests covering GitHub issues #45, #46, #47, #48, #54, #56, #57, #58, #59, #60, #63."""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP as NeuroMCPServer
from brain_memory.sqlite_store import SQLiteNeuroStore as SQLiteMemoryStore
from brain_memory.v10 import server as v10_server

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestForgetPersistenceAndFTS(unittest.TestCase):
    def test_forget_persists_counts_and_cleans_fts5(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mem.db"
            srv = NeuroMCPServer(store_path=db_path)
            srv.remember("Kestrel deploys on Friday")
            srv.remember("Kestrel uses port 8080")
            srv.remember("Kestrel owner is Priya")
            listed = srv.list_memories(limit=10, offset=0)
            target_id = listed["memories"][0]["neuron_id"]

            out = srv.forget([target_id])
            self.assertEqual(out["deleted"], 1)
            self.assertEqual(out["total_neurons"], 2)

            # Verify FTS5 external-content index actually dropped the deleted rowid (#46)
            con = srv.store._ensure_open()
            fts_rows = con.execute(
                "SELECT rowid FROM episodes_fts WHERE episodes_fts MATCH 'priya'"
            ).fetchall()
            self.assertEqual(fts_rows, [])

            # Reopen fresh process/store and confirm counts persisted (#45)
            fresh = SQLiteMemoryStore(db_path)
            total, sup = fresh.counts()
            self.assertEqual(total, 2)
            self.assertEqual(sup, 0)

    def test_non_alphanumeric_memory_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "mem.db"
            srv = NeuroMCPServer(store_path=db_path)
            with self.assertRaises(ValueError):
                srv.remember("🔥🚀✨")
            self.assertEqual(srv.stats()["neurons_allocated"], 0)


class TestMCPProtocolCompliance(unittest.TestCase):
    def _send_rpc(self, messages):
        with tempfile.TemporaryDirectory() as tmp:
            env = dict(os.environ)
            env["NEURO_STORE_PATH"] = os.path.join(tmp, "mem.db")
            inp = "\n".join(json.dumps(m) for m in messages) + "\n"
            proc = subprocess.run(
                [sys.executable, "-m", "brain_memory.mcp_server"],
                input=inp,
                text=True,
                capture_output=True,
                env=env,
                cwd=REPO_ROOT,
                timeout=10,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            return [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]

    def test_id_null_receives_response(self):
        # JSON-RPC 2.0: id: null MUST get a response; only omitted id is a notification (#59)
        replies = self._send_rpc([
            {"jsonrpc": "2.0", "id": None, "method": "ping"},
            {"jsonrpc": "2.0", "method": "notifications/initialized"},
        ])
        self.assertEqual(len(replies), 1)
        self.assertIn("id", replies[0])
        self.assertIsNone(replies[0]["id"])

    def test_missing_required_tool_arguments_return_error(self):
        # Omitting required 'text' / 'query' must report isError=True (#58)
        replies = self._send_rpc([
            {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "neuro_remember", "arguments": {}}},
            {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {}}},
        ])
        self.assertEqual(len(replies), 2)
        for r in replies:
            self.assertTrue(r["result"].get("isError"), f"Expected isError for {r}")


class TestNeuroUISecurityAndValidation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.httpd = ThreadingHTTPServer(("127.0.0.1", 0), v10_server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.thread = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def _req(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        conn.request(method, path, body=body, headers=hdrs)
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8", errors="replace")
        hdr_dict = dict(resp.getheaders())
        conn.close()
        return resp.status, hdr_dict, raw

    def test_rejects_foreign_origin_and_no_wildcard_cors(self):
        status, hdrs, _ = self._req("GET", "/api/state", headers={"Origin": "https://evil.example"})
        self.assertEqual(status, 403)
        self.assertNotEqual(hdrs.get("Access-Control-Allow-Origin"), "*")

    def test_rejects_non_object_json_body(self):
        status, _, _ = self._req("POST", "/api/ingest", body='"not-an-object"')
        self.assertEqual(status, 400)

    def test_rejects_unbounded_content_length(self):
        status, _, _ = self._req("POST", "/api/ingest", body="{}", headers={"Content-Length": "99999999"})
        self.assertEqual(status, 413)

    def test_rejects_non_numeric_top_k_and_threshold(self):
        s1, _, _ = self._req("POST", "/api/recall", body=json.dumps({"query": "hi", "top_k": "abc"}))
        s2, _, _ = self._req("POST", "/api/recall", body=json.dumps({"query": "hi", "threshold": "bad"}))
        self.assertEqual(s1, 400)
        self.assertEqual(s2, 400)

    def test_reset_requires_confirm(self):
        s1, _, _ = self._req("POST", "/api/reset", body=json.dumps({}))
        self.assertEqual(s1, 400)

    def test_rejects_deep_json_and_overflow_top_k(self):
        deep = "[" * 1100 + "]" * 1100
        s1, _, _ = self._req("POST", "/api/ingest", body=deep)
        s2, _, _ = self._req("POST", "/api/recall", body='{"query":"hi","top_k":1e999}')
        self.assertEqual(s1, 400)
        self.assertEqual(s2, 400)

    def test_rejects_oversized_query(self):
        big_q = "alpha " * 1000
        s, _, _ = self._req("POST", "/api/recall", body=json.dumps({"query": big_q}))
        self.assertEqual(s, 400)

    def test_v10_rejects_non_alphanumeric_memory(self):
        eng = v10_server.InstrumentedNeuroEngine()
        res = eng.ingest_with_trace("🔥🚀✨")
        self.assertNotEqual(res["status"], "saved")
        self.assertEqual(len(eng.packets), 0)

    def test_directory_store_path_raises_value_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = SQLiteMemoryStore(Path(tmp))
            with self.assertRaises(ValueError):
                store._ensure_open()


class TestReleaseMetadataSync(unittest.TestCase):
    def test_server_json_matches_pyproject_version(self):
        with open(os.path.join(REPO_ROOT, "server.json"), encoding="utf-8") as f:
            sj = json.load(f)
        with open(os.path.join(REPO_ROOT, "pyproject.toml"), encoding="utf-8") as f:
            py_version = ""
            for line in f:
                s = line.strip()
                if s.startswith('version = "') and s.endswith('"'):
                    py_version = s.split('"', 2)[1]
                    break
        self.assertTrue(py_version, "version not found in pyproject.toml")
        self.assertEqual(sj["version"], py_version)
        self.assertEqual(sj["packages"][0]["version"], py_version)

    def test_publish_mcp_sets_version_before_pypi_wait(self):
        with open(os.path.join(REPO_ROOT, ".github/workflows/publish-mcp.yml"), encoding="utf-8") as f:
            wf = f.read()
        self.assertLess(wf.index("Set the version from the tag"), wf.index("Wait for the package version to reach PyPI"))


if __name__ == "__main__":
    unittest.main()
