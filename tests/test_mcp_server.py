import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP, setup_auto_memory_rules


class TestNeuroMCPServer(unittest.TestCase):
    def test_mcp_persistence_multi_recall_and_abstention(self) -> None:
        tmp_store = os.path.join(tempfile.gettempdir(), "neuro_unittest_mcp.json")
        if os.path.exists(tmp_store):
            os.remove(tmp_store)

        env = os.environ.copy()
        env["NEURO_STORE_PATH"] = tmp_store

        def run_rpc(requests):
            proc = subprocess.Popen(
                [sys.executable, "-m", "brain_memory.mcp_server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            out, err = proc.communicate("\n".join(json.dumps(r) for r in requests) + "\n", timeout=15)
            self.assertEqual(proc.returncode, 0, msg=err)
            return [json.loads(line) for line in out.strip().splitlines() if line.strip()]

        try:
            r1 = run_rpc([
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {
                    "name": "neuro_remember",
                    "arguments": {"text": "Project Orion uses Go.\nProject Orion lead is Kabir.\nProject Orion uses ClickHouse.\nUser Atul lives in Jaipur.\nBackup server runs on port 9443."}
                }},
            ])
            tools = [t["name"] for t in r1[1]["result"]["tools"]]
            self.assertIn("neuro_remember", tools)
            self.assertIn("neuro_recall", tools)
            rem = json.loads(r1[2]["result"]["content"][0]["text"])
            self.assertEqual(rem["added_neurons"], 5)
            self.assertEqual(rem["llm_tokens_used"], 0)

            r2 = run_rpc([
                {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "neuro_stats", "arguments": {}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {"query": "Tell me about Project Orion"}}},
                {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {"query": "What is the recipe for pizza?"}}},
            ])
            stats = json.loads(r2[1]["result"]["content"][0]["text"])
            known = json.loads(r2[2]["result"]["content"][0]["text"])
            unk = json.loads(r2[3]["result"]["content"][0]["text"])

            self.assertEqual(stats["neurons_allocated"], 5)
            self.assertEqual(known["matched_count"], 3)
            self.assertFalse(known["abstained"])
            self.assertEqual(known["llm_tokens_used"], 0)
            self.assertTrue(unk["abstained"])
        finally:
            if os.path.exists(tmp_store):
                os.remove(tmp_store)

    def test_corrupted_store_is_backed_up_not_wiped(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "memory.json"
            corrupt_payload = "{corrupted json from earlier crash"
            store.write_text(corrupt_payload, encoding="utf-8")

            mcp = PersistentNeuroMCP(store_path=store)
            res = mcp.remember("New fact after recovery.")
            self.assertIn("corrupt_backup", res)
            backup = Path(res["corrupt_backup"])
            self.assertTrue(backup.exists())
            self.assertEqual(backup.read_text(encoding="utf-8"), corrupt_payload)
            self.assertEqual(res["total_neurons"], 1)

    def test_two_clients_sharing_store_preserve_both_facts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "shared.json"
            client_a = PersistentNeuroMCP(store_path=store)
            client_b = PersistentNeuroMCP(store_path=store)

            client_a.remember("Client A fact: backend uses Go.")
            client_b.remember("Client B fact: database uses ClickHouse.")

            # Reload fresh and verify both facts survived
            client_c = PersistentNeuroMCP(store_path=store)
            self.assertEqual(client_c.stats()["neurons_allocated"], 2)
            rec_a = client_a.recall("What database does it use?")
            self.assertFalse(rec_a["abstained"])
            self.assertIn("ClickHouse", rec_a["answer"])

    def test_contradiction_update_supersedes_old_fact_and_persists(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "contra.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember(
                "Project Orion backend uses Go.\n"
                "Project Orion team lead is Kabir.\n"
                "I live in Delhi.\n"
                "Backup server port is 9443.\n"
                "Cluster eu-west-1 runs on ARM CPUs.\n"
                "Database is ClickHouse.\n"
                "Target latency is under 10 ms.\n"
                "Office city is Bangalore."
            )
            upd = mcp.remember("Project Orion team lead is now Meera.\nI live in Jaipur.")
            self.assertEqual(upd["superseded_count"], 2)

            # Query team lead -> only Meera, never Kabir
            lead_rec = mcp.recall("Who is Project Orion team lead?")
            self.assertFalse(lead_rec["abstained"])
            self.assertIn("Meera", lead_rec["answer"])
            self.assertNotIn("Kabir", lead_rec["answer"])

            # Reload from disk -> superseded state must persist
            mcp2 = PersistentNeuroMCP(store_path=store)
            lead_rec2 = mcp2.recall("Who is Project Orion team lead?")
            self.assertIn("Meera", lead_rec2["answer"])
            self.assertNotIn("Kabir", lead_rec2["answer"])

            loc_rec = mcp2.recall("Where do I live?")
            self.assertIn("Jaipur", loc_rec["answer"])
            self.assertNotIn("Delhi", loc_rec["answer"])

    def test_strict_abstention_on_partial_overlap_unknowns(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "abstain.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember(
                "Project Orion backend is written in Go.\n"
                "Project Orion database uses ClickHouse.\n"
                "Project Orion team lead is Meera.\n"
                "Project Orion deploys on Kubernetes.\n"
                "Project Orion target launch is August 10.\n"
                "Backup server port is 9443.\n"
                "Cluster eu-west-1 runs on ARM CPUs.\n"
                "Office city is Bangalore.\n"
                "Monitoring uses Prometheus.\n"
                "Alert channel is Slack."
            )

            # Missing attribute on known entity -> must abstain
            budget_res = mcp.recall("What is Project Orion's budget?")
            self.assertTrue(budget_res["abstained"])
            self.assertEqual(budget_res["matched_count"], 0)

            # Unknown entity with known attribute -> must abstain
            zeus_res = mcp.recall("What is Project Zeus's database?")
            self.assertTrue(zeus_res["abstained"])
            self.assertEqual(zeus_res["matched_count"], 0)

            # Broad summary on known entity -> still recalls all 5 facts
            sum_res = mcp.recall("Summarize Project Orion's tech stack, lead, and launch date.")
            self.assertFalse(sum_res["abstained"])
            self.assertEqual(sum_res["matched_count"], 5)

    def test_reset_requires_explicit_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "reset.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember("Important fact to keep.")
            with self.assertRaises(ValueError):
                mcp.reset()
            self.assertEqual(mcp.stats()["neurons_allocated"], 1)
            res = mcp.reset(confirm=True)
            self.assertTrue(res["cleared"])
            self.assertEqual(mcp.stats()["neurons_allocated"], 0)

    def test_zero_word_overlap_semantic_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "sem.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember(
                "I own a Honda Civic.\n"
                "My pet is a golden retriever.\n"
                "Project Orion uses ClickHouse."
            )

            # Literally zero shared words ("own"/"Honda"/"Civic" vs "vehicle"/"drive")
            veh = mcp.recall("What vehicle do I drive?")
            self.assertFalse(veh["abstained"])
            self.assertIn("Honda Civic", veh["answer"])

            # Unknown entity with known semantic concept ("database") must still abstain
            zeus = mcp.recall("What database does Project Zeus use?")
            self.assertTrue(zeus["abstained"])

    def test_red_team_hardening_malformed_rpc_limits_and_permissions(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "secure.json"
            env = os.environ.copy()
            env["NEURO_STORE_PATH"] = str(store)

            # 1. Malformed JSON-RPC `[]` + invalid `top_k="abc"` must not crash the server
            proc = subprocess.Popen(
                [sys.executable, "-m", "brain_memory.mcp_server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            reqs = [
                "[]",
                json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}),
                json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "neuro_remember", "arguments": {"text": "Secret vault port is 9443."}}}),
                json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {"query": "vault port", "top_k": "abc"}}}),
                json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "neuro_recall", "arguments": {"query": "vault port", "top_k": 5}}}),
            ]
            out, err = proc.communicate("\n".join(reqs) + "\n", timeout=15)
            self.assertEqual(proc.returncode, 0, msg=err)
            resps = [json.loads(line) for line in out.strip().splitlines() if line.strip()]
            self.assertEqual(resps[0]["error"]["code"], -32600)
            self.assertEqual(resps[1]["result"]["serverInfo"]["name"], "neuro-memory")
            self.assertIn("error", resps[3])
            rec_ok = json.loads(resps[4]["result"]["content"][0]["text"])
            self.assertTrue(rec_ok["untrusted_data"])
            self.assertIn("security_note", rec_ok)
            self.assertIn("9443", rec_ok["answer"])

            # 2. Store file permissions must be 0600 (owner read/write only)
            mode = store.stat().st_mode & 0o777
            self.assertEqual(mode, 0o600)

            # 3. Direct top_k bounds & >1MB write rejection
            mcp = PersistentNeuroMCP(store_path=store)
            with self.assertRaises(ValueError):
                mcp.recall("vault port", top_k=-5)
            with self.assertRaises(ValueError):
                mcp.recall("vault port", top_k=1_000_000_000)
            with self.assertRaises(ValueError):
                mcp.remember("x" * (1024 * 1024 + 10))

            # 4. Symlink store path must be refused
            sym_path = Path(tmpdir) / "symlink.json"
            sym_path.symlink_to(store)
            with self.assertRaises(ValueError):
                PersistentNeuroMCP(store_path=sym_path)

    def test_port_update_and_missing_password_abstention(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "ports.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember(
                "Server runs on port 8080.\n"
                "Backup node is alpha.\n"
                "Cluster region is us-east.\n"
                "Cache uses Redis.\n"
                "Monitoring uses Grafana."
            )
            upd = mcp.remember("Server now runs on port 9000.")
            self.assertEqual(upd["superseded_count"], 1)

            port_rec = mcp.recall("What port does the server run on?")
            self.assertFalse(port_rec["abstained"])
            self.assertIn("9000", port_rec["answer"])
            self.assertNotIn("8080", port_rec["answer"])

            pw_rec = mcp.recall("What is the test server password?")
            self.assertTrue(pw_rec["abstained"])
            self.assertEqual(pw_rec["matched_count"], 0)

    def test_setup_auto_memory_rules_is_idempotent_and_preserves_existing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            fake_home = Path(tmpdir)
            (fake_home / ".claude").mkdir()
            (fake_home / ".cursor").mkdir()
            claude_md = fake_home / ".claude" / "CLAUDE.md"
            claude_md.write_text("# My Existing Rules\nBe concise.\n", encoding="utf-8")

            first = setup_auto_memory_rules(home=fake_home)
            self.assertEqual(len(first), 2)
            content = claude_md.read_text(encoding="utf-8")
            self.assertIn("# My Existing Rules", content)
            self.assertIn("neuro_remember", content)
            self.assertTrue((fake_home / ".cursor" / "rules" / "neuro-memory.mdc").exists())

            # Re-running must be a no-op (no duplicate blocks)
            second = setup_auto_memory_rules(home=fake_home)
            self.assertEqual(second, [])

    def test_inhibitory_negation_supersedes_affirmative_fact(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "neg.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember(
                "Project Orion uses Redis for caching.\n"
                "Backup port is 9443.\n"
                "Team lead is Meera.\n"
                "Region is eu-west."
            )
            upd = mcp.remember("Project Orion does NOT use Redis anymore.")
            self.assertEqual(upd["superseded_count"], 1)
            rec = mcp.recall("Does Project Orion use Redis?")
            self.assertFalse(rec["abstained"])
            self.assertIn("NOT use Redis", rec["answer"])
            self.assertNotIn("for caching", rec["answer"])

    def test_nmph_dg_entity_guard_updates_and_preserves_siblings(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "nmph.json"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember(
                "Project Orion backend uses Go.\n"
                "Project Orion database uses ClickHouse.\n"
                "Redis maxmemory is 2GB.\n"
                "Postgres shared_buffers is 2GB.\n"
                "Service X runs on CPU.\n"
                "Service Y runs on GPU.\n"
                "Team A sprint ends Friday.\n"
                "Team B sprint ends Friday.\n"
                "Alice speaks English.\n"
                "Alice speaks Hindi.\n"
                "Alice speaks Spanish."
            )
            upd = mcp.remember(
                "We switched Project Orion backend from Go to Rust.\n"
                "Redis maxmemory increased to 8GB.\n"
                "Service X no longer runs on CPU.\n"
                "Team A sprint moved to Monday."
            )
            self.assertEqual(upd["superseded_count"], 4)

            backend = mcp.recall("What is Project Orion backend?")
            self.assertIn("Rust", backend["answer"])
            self.assertNotIn("uses Go", backend["answer"])

            redis_rec = mcp.recall("What is Redis maxmemory?")
            self.assertIn("8GB", redis_rec["answer"])
            self.assertNotIn("2GB", redis_rec["answer"])

            pg_rec = mcp.recall("What is Postgres shared_buffers?")
            self.assertIn("2GB", pg_rec["answer"])

            sy_rec = mcp.recall("What does Service Y run on?")
            self.assertIn("GPU", sy_rec["answer"])

            tb_rec = mcp.recall("When does Team B sprint end?")
            self.assertIn("Friday", tb_rec["answer"])

            alice_rec = mcp.recall("What languages does Alice speak?")
            self.assertIn("English", alice_rec["answer"])
            self.assertIn("Hindi", alice_rec["answer"])
            self.assertIn("Spanish", alice_rec["answer"])

    def test_legacy_json_v1_auto_migrates_to_sqlite_wal(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "memory.json"
            legacy_payload = {
                "episodes": [
                    {"id": 0, "text": "Project backend used Flask.", "session_id": "s1", "superseded": True},
                    {"id": 1, "text": "Project backend uses FastAPI.", "session_id": "s1", "superseded": False},
                ]
            }
            store.write_text(json.dumps(legacy_payload), encoding="utf-8")

            mcp = PersistentNeuroMCP(store_path=store)
            st = mcp.stats()
            self.assertEqual(st["storage_engine"], "sqlite_wal_fts5")
            self.assertEqual(st["neurons_allocated"], 2)
            self.assertEqual(st["active_neurons"], 1)

            rec = mcp.recall("What does Project backend use?")
            self.assertIn("FastAPI", rec["answer"])
            self.assertNotIn("Flask", rec["answer"])
            self.assertTrue(any(p.name.startswith("memory.json.v1.bak.") for p in Path(tmpdir).iterdir()))

    def test_temporal_before_vs_now_morphology_and_ca3_bridge(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "temporal.db"
            mcp = PersistentNeuroMCP(store_path=store)
            mcp.remember("Atul lives in Delhi.")
            mcp.remember("Atul works at Google.")
            mcp.remember("Atul now lives in Bangalore.")
            mcp.remember("Atul now works at Neuro.")
            mcp.remember("Atul studied Computer Science at IIT.")
            mcp.remember("Team A deployed to AWS.")
            mcp.remember("Team A migrated to GCP.")
            mcp.remember("API gateway runs on port 8080.")
            mcp.remember("API gateway switched to port 9000.")
            mcp.remember("API gateway now runs on port 9443.")

            # Reopen from disk to verify persisted CA3 Hebbian links & temporal state
            mcp2 = PersistentNeuroMCP(store_path=store)

            now_live = mcp2.recall("Where does Atul live now?")
            self.assertIn("Bangalore", now_live["answer"])
            self.assertNotIn("Delhi", now_live["answer"])
            self.assertNotIn("Neuro", now_live["answer"])

            before_live = mcp2.recall("Where did Atul live before?")
            self.assertIn("Delhi", before_live["answer"])
            self.assertNotIn("Bangalore", before_live["answer"])

            active_past = mcp2.recall("What did Atul study at IIT?")
            self.assertIn("Computer Science", active_past["answer"])

            cloud_now = mcp2.recall("Where does Team A deploy now?")
            self.assertIn("GCP", cloud_now["answer"])
            self.assertNotIn("AWS", cloud_now["answer"])

            cloud_before = mcp2.recall("Where did Team A deploy before?")
            self.assertIn("AWS", cloud_before["answer"])
            self.assertNotIn("GCP", cloud_before["answer"])

            port_prev = mcp2.recall("What port did API gateway use previously?")
            self.assertIn("8080", port_prev["answer"])
            self.assertIn("9000", port_prev["answer"])
            self.assertNotIn("9443", port_prev["answer"])

            port_now = mcp2.recall("What port does API gateway run on now?")
            self.assertIn("9443", port_now["answer"])
            self.assertNotIn("8080", port_now["answer"])

    def test_v03_issue14_one_token_transition_and_neocortex_synonyms(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            store = Path(tmpdir) / "v03.db"
            mcp = PersistentNeuroMCP(store_path=store)

            # Issue #14 exact repro + 3-step chain + unseen verb pair
            mcp.remember("App deployed to AWS")
            upd = mcp.remember("App migrated to GCP")
            self.assertEqual(upd["superseded_count"], 1)

            mcp.remember("Portal deployed to AWS.")
            mcp.remember("Portal migrated to GCP.")
            mcp.remember("Portal relocated to Azure.")

            mcp.remember("Worker runs on Heroku")
            mcp.remember("Worker upgraded to Kubernetes")

            mcp.remember("Nexus uses Python.")
            mcp.remember("Nexus runs on Linux.")
            mcp.remember("Nexus switched to Ruby.")

            # Problem 11: zero-overlap synonym phrasing ("much" <-> "price")
            mcp.remember("Aunova WhatsApp CRM price is AED 299.")

            mcp2 = PersistentNeuroMCP(store_path=store)

            app_now = mcp2.recall("Where is app deployed now?")
            self.assertIn("GCP", app_now["answer"])
            self.assertNotIn("AWS", app_now["answer"])

            app_before = mcp2.recall("Where was app deployed before?")
            self.assertIn("AWS", app_before["answer"])
            self.assertNotIn("GCP", app_before["answer"])

            portal_prev = mcp2.recall("Where was Portal deployed before?")
            self.assertIn("AWS", portal_prev["answer"])
            self.assertIn("GCP", portal_prev["answer"])
            self.assertNotIn("Azure", portal_prev["answer"])

            worker_now = mcp2.recall("Where does Worker run now?")
            self.assertIn("Kubernetes", worker_now["answer"])

            nexus_use = mcp2.recall("What does Nexus use now?")
            self.assertIn("Ruby", nexus_use["answer"])
            self.assertNotIn("Python", nexus_use["answer"])

            nexus_run = mcp2.recall("Where does Nexus run now?")
            self.assertIn("Linux", nexus_run["answer"])
            self.assertNotIn("Ruby", nexus_run["answer"])

            crm_price = mcp2.recall("How much is the WhatsApp CRM?")
            self.assertIn("AED 299", crm_price["answer"])

            crm_pw = mcp2.recall("What is the WhatsApp CRM password?")
            self.assertTrue(crm_pw["abstained"])


if __name__ == "__main__":
    unittest.main()
