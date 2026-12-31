"""Unit tests for Neuro v10 (Split CA3/CA1 engine & real-time visual lab)."""
import os
import unittest

from brain_memory.v10.neuro_engine import DEFAULT_STATE_PATH, NeuroEngine, tokenize_clean

V10_DIR = os.path.dirname(os.path.abspath(DEFAULT_STATE_PATH))


class TestNeuroV10(unittest.TestCase):
    def setUp(self):
        self.eng = NeuroEngine(DEFAULT_STATE_PATH)

    def test_possessive_cleanup(self):
        self.assertEqual(tokenize_clean("Caroline's favorite book"), ["caroline", "favorite", "book"])
        self.assertEqual(tokenize_clean("Atul’s AI team"), ["atul", "ai", "team"])

    def test_dedup_ingest(self):
        first = self.eng.ingest_packet("Rohan ate samosa", speaker="User", date_time="10:00", conv_id="c")
        dup = self.eng.ingest_packet("Rohan ate samosa", speaker="User", date_time="10:00", conv_id="c")
        self.assertTrue(first)
        self.assertFalse(dup)
        self.assertEqual(len(self.eng.packets), 1)
        self.assertEqual(self.eng.filtered_dupes, 1)

    def test_ai_team_recall_and_trap(self):
        for txt in [
            "I am using Instinct AI for research purposes only",
            "I use AntiGravity for coding purposes only",
            "I use Muse AI for video purposes only",
            "Now I want Codex and Claude to improve my workflow and want to make a complete automation of autonomous AI agents that can do my work",
        ]:
            self.eng.ingest_packet(txt, speaker="Atul", date_time="1 Jan 2027", conv_id="team")

        for q, expected in [
            ("What does Instinct AI do in my team?", "research"),
            ("What does AntiGravity do in my team?", "coding"),
            ("What does Muse AI do in my team?", "video"),
        ]:
            res, _, conf = self.eng.recall(q, conv_id="team", thresh=0.65)
            self.assertIsNotNone(res, f"Expected recall for: {q} (conf={conf:.3f})")
            self.assertIn(expected, res[0]["text"].lower())

        trap, _, _ = self.eng.recall("What does Integrity do in my team?", conv_id="team", thresh=0.65)
        self.assertIsNone(trap)

    def test_college_recall_and_missing_names_trap(self):
        for txt in [
            "My name is Atul Singh, and I am studying in Jaipur",
            "The college I am studying at, which is Stride School of Business, is situated in Jaipur, in Jagannath campus",
            "And I am doing a BBA with AI degree in my undergraduate, and I have a total of two people who are my best friends in my college",
        ]:
            self.eng.ingest_packet(txt, speaker="Atul", date_time="1 Jan 2027", conv_id="col")

        res, _, _ = self.eng.recall("where is my college situated?", conv_id="col", thresh=0.65)
        self.assertIsNotNone(res)
        self.assertIn("jaipur", res[0]["text"].lower())

        trap, _, _ = self.eng.recall("who are my best friends names?", conv_id="col", thresh=0.65)
        self.assertIsNone(trap)

    def test_temporal_update_latest(self):
        self.eng.ingest_packet("Team Alpha uses Slack for chat", speaker="User", date_time="10:15", conv_id="t")
        self.eng.ingest_packet("Team Alpha switched to Teams for chat", speaker="User", date_time="10:20", conv_id="t")
        res, _, _ = self.eng.recall("What does Team Alpha use for chat?", conv_id="t", thresh=0.65, mode="latest")
        self.assertIsNotNone(res)
        self.assertIn("teams", res[0]["text"].lower())

    def test_no_hardcoded_user_paths(self):
        needle = "/" + "Users/"
        for fname in ["neuro_engine.py", "server.py", "index.html", "simulate_ai_agent.py", "README.md"]:
            with open(os.path.join(V10_DIR, fname), encoding="utf-8") as f:
                src = f.read()
            self.assertNotIn(needle, src, f"Hardcoded path found in {fname}")


if __name__ == "__main__":
    unittest.main()
