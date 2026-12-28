"""Problem 15: question wording must not push an answerable short query under the floor.

"Neuro" retrieves on a store that knows about Neuro. "What is Neuro?" abstained, because
the framing words are counted in candidate scoring: the same row scores 11.8 for "Neuro"
and 2.49 for "What is Neuro?", and the floor is 2.5.

Plain unittest: the repository runs `python3 -m unittest discover -s tests`.
"""

import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP, _content_query

FACTS = [
    "Neuro is a memory layer for AI agents.",
    "Neuro is published on PyPI as neuro-agent-memory.",
    "Atul maintains the neuro-agent-memory package.",
    "Project Orion deploys on Kubernetes.",
]


class ShortQueryFloorTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")
        for fact in FACTS:
            self.brain.remember(fact)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    # --- the reported cases ----------------------------------------------

    def test_question_form_of_a_bare_entity_answers(self) -> None:
        r = self.brain.recall("What is Neuro?")
        self.assertFalse(r["abstained"], "question wording pushed it under the floor")
        self.assertIn("Neuro", r["answer"])

    def test_bare_entity_still_answers(self) -> None:
        r = self.brain.recall("Neuro")
        self.assertFalse(r["abstained"])
        self.assertIn("Neuro", r["answer"])

    def test_tell_me_about_answers(self) -> None:
        r = self.brain.recall("Tell me about Neuro")
        self.assertFalse(r["abstained"])

    def test_package_name_question_answers(self) -> None:
        r = self.brain.recall("What is neuro-agent-memory?")
        self.assertFalse(r["abstained"])
        self.assertIn("neuro-agent-memory", r["answer"])

    def test_package_owner_question_answers(self) -> None:
        r = self.brain.recall("What is Atul's package?")
        self.assertFalse(r["abstained"])
        self.assertIn("neuro-agent-memory", r["answer"])

    # --- what must still abstain -----------------------------------------

    def test_unrelated_question_still_abstains(self) -> None:
        r = self.brain.recall("What is the capital of France?")
        self.assertTrue(r["abstained"], r["answer"])

    def test_unknown_attribute_still_abstains(self) -> None:
        r = self.brain.recall("What is Atul's blood group?")
        self.assertTrue(r["abstained"], r["answer"])

    # --- the helper ------------------------------------------------------

    def test_content_query_strips_framing(self) -> None:
        self.assertEqual(_content_query("What is Neuro?"), "Neuro")
        self.assertEqual(_content_query("Tell me about Neuro"), "Neuro")
        self.assertEqual(_content_query("Neuro"), "Neuro")

    def test_content_query_keeps_the_content_words(self) -> None:
        self.assertEqual(_content_query("Where does Atul live now?"), "Atul live now")


if __name__ == "__main__":
    unittest.main()


class FramingAndPastCombinedTest(unittest.TestCase):
    """The case neither PR tested alone: a past-marked question that also carries framing."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")
        self.brain.remember("Atul lives in Delhi.")
        self.brain.remember("Atul now lives in Bangalore.")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_framed_past_question_returns_the_old_value(self) -> None:
        # "what" is framing (#24), "before" is a past marker (#18): both strips have to apply.
        r = self.brain.recall("What did Atul live in before?")
        self.assertFalse(r["abstained"], "framing plus a past marker dropped the historical hit")
        self.assertIn("Delhi", r["answer"])

    def test_framed_previously_question_returns_the_old_value(self) -> None:
        # "previously" is in #18's marker list and not in #24's framing list.
        r = self.brain.recall("What did Atul live in previously?")
        self.assertFalse(r["abstained"])
        self.assertIn("Delhi", r["answer"])

    def test_unframed_past_question_still_returns_the_old_value(self) -> None:
        r = self.brain.recall("Where did Atul live before?")
        self.assertFalse(r["abstained"])
        self.assertIn("Delhi", r["answer"])

    def test_framed_present_question_returns_the_current_value(self) -> None:
        r = self.brain.recall("Where does Atul live now?")
        self.assertFalse(r["abstained"])
        self.assertIn("Bangalore", r["answer"])

    def test_framed_past_question_about_nothing_still_abstains(self) -> None:
        r = self.brain.recall("What did Atul say before?")
        self.assertTrue(r["abstained"], r["answer"])
