"""A capitalised word at the start of a sentence is grammar, not a name.

The case-invariant entity gate promotes a query word to an entity when a stored line capitalises
it. Sentence-initial capitals are capitalised by the language, not because the word is a name:
"Team Alpha switched to Linear for chat." turned "team" into an entity for "Who manages the team
behind the Stripe webhook?", which both tightened the gate and removed "team" from the query's
content words, so the one line that carried the answer's link was dropped and the query abstained.
"""
import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class SentenceInitialCapitalTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.engine = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "s.json")
        self.engine.remember("Kabir manages the Payments team.")
        self.engine.remember("Payments team owns the Stripe webhook.")
        self.engine.remember("Team Alpha switched to Linear for chat.")

    def test_a_sentence_initial_capital_does_not_become_an_entity(self) -> None:
        question = "Who manages the team behind the Stripe webhook?"
        entities, _attr, _broad = self.engine._extract_query_constraints(question)
        result = self.engine.recall(question)
        self.assertNotIn("team", entities, "the gate must not promote 'Team' at the start of a sentence")
        self.assertFalse(result["abstained"], "recall must not promote sentence-initial 'Team' into an entity")
        self.assertIn("Kabir", result["answer"])

    def test_the_bridging_line_is_still_returned(self) -> None:
        result = self.engine.recall("Who manages the team behind the Stripe webhook?")
        self.assertFalse(result["abstained"], result["answer"])
        self.assertIn("Kabir", result["answer"])


if __name__ == "__main__":
    unittest.main()
