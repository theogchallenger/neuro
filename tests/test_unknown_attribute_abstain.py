"""Issue #17: an unknown attribute on a known entity must abstain, not answer.

The store knows Project Orion's port, backend, lead, deploy target and launch
date. It knows nothing about a budget, a designer or a release date. Before the
fix the co-occurrence bridge let one attribute word through on its own
("budget" -> "server" scores 0.40) and recall returned the port fact.

Plain unittest: the repository runs `python3 -m unittest discover -s tests`.
"""

import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP

FACTS = [
    "Project Orion server port is 8080.",
    "Project Orion backend is written in Go.",
    "Project Orion team lead is Kabir.",
    "Project Orion deploys on Kubernetes.",
    "Project Orion target launch is August 10.",
    "Aunova WhatsApp CRM price is AED 299.",
]


class UnknownAttributeAbstainTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")
        for fact in FACTS:
            self.brain.remember(fact)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # --- the reported bug -------------------------------------------------

    def test_unknown_attribute_abstains(self) -> None:
        r = self.brain.recall("What is Project Orion budget?")
        self.assertTrue(r["abstained"], r["answer"])
        self.assertEqual(r["answer"], "")

    def test_unknown_attribute_possessive_abstains(self) -> None:
        r = self.brain.recall("What is Project Orion's budget?")
        self.assertTrue(r["abstained"], r["answer"])

    def test_unknown_attribute_with_value_cue_abstains(self) -> None:
        r = self.brain.recall("How much is the Project Orion budget?")
        self.assertTrue(r["abstained"], r["answer"])

    def test_two_unknown_attributes_abstain(self) -> None:
        r = self.brain.recall("What are Project Orion's budget and release date?")
        self.assertTrue(r["abstained"], r["answer"])

    # --- what must keep working ------------------------------------------

    def test_known_attribute_still_answers(self) -> None:
        r = self.brain.recall("What is Project Orion's server port?")
        self.assertFalse(r["abstained"])
        self.assertIn("8080", r["answer"])

    def test_known_attribute_alone_still_answers(self) -> None:
        r = self.brain.recall("What is Project Orion's port?")
        self.assertFalse(r["abstained"])
        self.assertIn("8080", r["answer"])

    def test_known_attribute_in_question_form_still_answers(self) -> None:
        r = self.brain.recall("Who is the Project Orion team lead?")
        self.assertFalse(r["abstained"])
        self.assertIn("Kabir", r["answer"])

    def test_corroborated_synonym_still_answers(self) -> None:
        # "cost" is not in the stored sentence, but the query also names the entity
        # and the object, so the bridge has corroboration and must still work.
        r = self.brain.recall("What is the cost of the Aunova WhatsApp CRM?")
        self.assertFalse(r["abstained"], r["answer"])
        self.assertIn("AED 299", r["answer"])

    def test_value_cue_alone_still_answers(self) -> None:
        # "How much" asks for a value rather than naming an attribute; this is the
        # v0.3 synonym case from issue #14 and it must not regress.
        r = self.brain.recall("How much is the WhatsApp CRM?")
        self.assertFalse(r["abstained"], r["answer"])
        self.assertIn("AED 299", r["answer"])

    def test_unknown_entity_still_abstains(self) -> None:
        r = self.brain.recall("What is Zenith's budget?")
        self.assertTrue(r["abstained"])

    def test_unknown_topic_still_abstains(self) -> None:
        r = self.brain.recall("What is the capital of France?")
        self.assertTrue(r["abstained"])


if __name__ == "__main__":
    unittest.main()
