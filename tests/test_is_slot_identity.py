"""Problem 26: two different "is" facts about one entity must not share one slot.

Storing Atul's age and then his degree currently supersedes the age, because both
sentences reduce to the slot "is:atul". The age is gone and an age question can be
answered with the degree. Both insertion orders are wrong today.

Plain unittest: the repository runs `python3 -m unittest discover -s tests`.
"""

import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class IsSlotIdentityTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # --- the reported bug, both orders -----------------------------------

    def test_age_survives_a_later_degree(self) -> None:
        self.brain.remember("Atul is 30 years old.")
        second = self.brain.remember("Atul is a graduate.")
        self.assertEqual(second["superseded_count"], 0, "the degree superseded the age")
        self.assertEqual(self.brain.stats()["active_neurons"], 2)

    def test_age_survives_a_later_degree_reverse_order(self) -> None:
        self.brain.remember("Atul is a graduate.")
        second = self.brain.remember("Atul is 30 years old.")
        self.assertEqual(second["superseded_count"], 0, "the age superseded the degree")
        self.assertEqual(self.brain.stats()["active_neurons"], 2)

    # Attribute-phrased questions ("How old is Atul?", "What is Atul's degree?") abstain on
    # main for a different reason: a short query falls under the abstention floor. That is
    # problem 15 and it is fixed separately. Here the question is the storage question: is
    # the fact still there at all? It is, so naming it retrieves it.

    def test_age_fact_is_still_retrievable(self) -> None:
        self.brain.remember("Atul is 30 years old.")
        self.brain.remember("Atul is a graduate.")
        r = self.brain.recall("Atul is 30 years old?")
        self.assertFalse(r["abstained"], "the age was lost")
        self.assertIn("30", r["answer"])

    def test_degree_fact_is_still_retrievable(self) -> None:
        self.brain.remember("Atul is 30 years old.")
        self.brain.remember("Atul is a graduate.")
        r = self.brain.recall("Atul is a graduate?")
        self.assertFalse(r["abstained"], "the degree was lost")
        self.assertIn("graduate", r["answer"])

    # --- what must keep superseding --------------------------------------

    def test_a_new_age_still_supersedes_the_old_age(self) -> None:
        self.brain.remember("Atul is 30 years old.")
        second = self.brain.remember("Atul is 31 years old.")
        self.assertEqual(second["superseded_count"], 1)
        self.assertIn("31", self.brain.recall("Atul is 31 years old?")["answer"])

    def test_a_move_still_supersedes_the_old_city(self) -> None:
        self.brain.remember("Atul lives in Delhi.")
        second = self.brain.remember("Atul now lives in Bangalore.")
        self.assertEqual(second["superseded_count"], 1)
        self.assertIn("Bangalore", self.brain.recall("Where does Atul live now?")["answer"])


if __name__ == "__main__":
    unittest.main()
