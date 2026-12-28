"""Scale abstain: a word query must not match a row just because the row has a number.

Found with the 1,000,000-row ingest. On a store of daily log lines, "What is the
recipe for dish number 0?" returned two log lines instead of abstaining, because
the paraphrase path bridges "number" to a digit ("number" -> "188" scores 0.57)
and two of the three query words aligned to an unrelated row.

Plain unittest: the repository runs `python3 -m unittest discover -s tests`.
"""

import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class ScaleAbstainTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")
        # A numeric, homogeneous corpus: the shape that produced the wrong answers at 1M rows.
        lines = [
            f"Daily ops log #{i}: cluster eu-west-{i % 5} processed {100 + i} % 99 SLA note."
            for i in range(200)
        ]
        for k in range(0, len(lines), 100):
            self.brain.remember("\n".join(lines[k:k + 100]))

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_unrelated_query_with_number_word_abstains(self) -> None:
        r = self.brain.recall("What is the recipe for dish number 0?")
        self.assertTrue(r["abstained"], r["answer"])

    def test_unrelated_query_with_number_word_abstains_again(self) -> None:
        r = self.brain.recall("What is the recipe for dish number 42?")
        self.assertTrue(r["abstained"], r["answer"])

    def test_unrelated_query_with_quantity_word_abstains(self) -> None:
        r = self.brain.recall("How many invoices did the bakery send?")
        self.assertTrue(r["abstained"], r["answer"])

    def test_numeric_fact_still_answers(self) -> None:
        self.brain.remember("Project Orion server port is 8080.")
        r = self.brain.recall("What is the Project Orion port?")
        self.assertFalse(r["abstained"], r["answer"])
        self.assertIn("8080", r["answer"])

    def test_zero_overlap_paraphrase_still_answers(self) -> None:
        # Guards the paraphrase path the fix touches: the words differ, the meaning does not.
        self.brain.remember("The mobile app uses Flutter.")
        r = self.brain.recall("Which framework powers the phone application?")
        self.assertFalse(r["abstained"], r["answer"])
        self.assertIn("Flutter", r["answer"])


if __name__ == "__main__":
    unittest.main()
