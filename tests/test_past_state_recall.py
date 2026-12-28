"""Past-state recall: asking about a superseded value has to work.

These tests fail on 0.3.0 ("Where did Atul live before?" abstains) and pass once recall
matches a historical question on its content words instead of on the word "before".

Plain unittest on purpose: the repository runs `python3 -m unittest discover -s tests`
in CI, so these must not need pytest.
"""

import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class PastStateRecallTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.brain = PersistentNeuroMCP(store_path=self.tmp_path / "neuro.db")
        self.brain.remember("Atul lives in Delhi")
        self.brain.remember("Atul now lives in Bangalore")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_before_question_returns_superseded_value(self) -> None:
        r = self.brain.recall("Where did Atul live before?")
        self.assertFalse(r["abstained"])
        self.assertIn("Delhi", r["answer"])

    def test_previously_phrasing_also_works(self) -> None:
        r = self.brain.recall("Where did Atul live previously?")
        self.assertFalse(r["abstained"])
        self.assertIn("Delhi", r["answer"])

    def test_present_question_still_returns_current_value(self) -> None:
        r = self.brain.recall("Where does Atul live now?")
        self.assertFalse(r["abstained"])
        self.assertIn("Bangalore", r["answer"])

    def test_before_and_now_are_not_confused(self) -> None:
        before = self.brain.recall("Where did Atul live before?")
        now = self.brain.recall("Where does Atul live now?")
        self.assertIn("Delhi", before["answer"])
        self.assertNotIn("Bangalore", before["answer"])
        self.assertIn("Bangalore", now["answer"])
        self.assertNotIn("Delhi", now["answer"])

    def test_naming_the_old_value_still_works(self) -> None:
        r = self.brain.recall("Did Atul live in Delhi?")
        self.assertFalse(r["abstained"])
        self.assertIn("Delhi", r["answer"])

    def test_abstains_when_there_is_no_history(self) -> None:
        m = PersistentNeuroMCP(store_path=self.tmp_path / "fresh.db")
        m.remember("Atul lives in Delhi")
        r = m.recall("Where did Atul live before?")
        self.assertTrue(r["abstained"])
        self.assertEqual(r["answer"], "")

    def test_abstains_on_unanswerable_question(self) -> None:
        r = self.brain.recall("What is Atul's blood group?")
        self.assertTrue(r["abstained"])
        self.assertEqual(r["answer"], "")

    def test_past_marker_does_not_answer_a_different_question(self) -> None:
        # "say" never appears in the stored rows, so this must not fall back to the city fact.
        r = self.brain.recall("What did Atul say before?")
        self.assertTrue(r["abstained"])


if __name__ == "__main__":
    unittest.main()
