"""A line shaped "Name: text" is a speaker turn, not a key-value fact.

Pattern 1 of `_extract_slot` reads any "Word: rest of line" as a field with a value. A
transcript turn, "Caroline: I went to a support group yesterday", has the same shape, so
every later line from Caroline landed in one slot and the conversation collapsed to about
one memory per speaker. Measured on the LoCoMo turn files, 24.6% and 26.0% of episodes were
superseded at ingestion with the speaker prefix, against 1.4% and 3.7% without it, and
320 of 331 superseded episodes in conv-26 carried a kv: slot.

What must keep working: a genuine update still supersedes, in both directions, and a real
key-value memory the user stored still supersedes when its value changes.

Plain unittest: the repository runs `python3 -m unittest discover -s tests`.
"""

import tempfile
import unittest
from pathlib import Path

from brain_memory.mcp_server import PersistentNeuroMCP


class SpeakerTurnTest(unittest.TestCase):
    """Speaker-prefixed turns must not share a slot."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_speaker_turns_do_not_supersede_each_other(self) -> None:
        turns = [
            "Caroline: I went to a LGBTQ support group yesterday.",
            "Caroline: The transgender stories were inspiring.",
            "Caroline: I am planning to continue my education.",
            "Caroline: My sister is proud of me.",
        ]
        for turn in turns:
            result = self.brain.remember(turn)
            self.assertEqual(result["superseded_count"], 0, f"turn superseded another: {turn}")
        self.assertEqual(self.brain.stats()["active_neurons"], len(turns))

    def test_a_speaker_turn_gets_no_key_value_slot(self) -> None:
        self.assertEqual(
            PersistentNeuroMCP._extract_slot("Caroline: I went to a support group yesterday."),
            None,
        )

    def test_a_short_speaker_reply_gets_no_key_value_slot(self) -> None:
        self.assertEqual(PersistentNeuroMCP._extract_slot("Caroline: Hey Mel!"), None)

    def test_transcript_labels_are_not_fields(self) -> None:
        for line in ("user: hello there", "assistant: sure, here you go", "system: restarted"):
            self.assertEqual(PersistentNeuroMCP._extract_slot(line), None, line)


class GenuineKeyValueTest(unittest.TestCase):
    """A real field with a real value still parses and still supersedes."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_server_port_still_parses(self) -> None:
        slot = PersistentNeuroMCP._extract_slot("Server port: 9000")
        self.assertIsNotNone(slot)
        self.assertEqual(slot[0], "kv:server port")

    def test_updating_a_key_value_fact_supersedes_the_old_value(self) -> None:
        self.brain.remember("Server port: 9000")
        second = self.brain.remember("Server port: 9443")
        self.assertEqual(second["superseded_count"], 1)
        self.assertEqual(self.brain.stats()["active_neurons"], 1)


class BeforeAfterStillSupersedesTest(unittest.TestCase):
    """The behaviour PR 18 fixed must not regress, in either direction."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.brain = PersistentNeuroMCP(store_path=Path(self._tmp.name) / "neuro.db")

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_lives_in_then_now_lives_in(self) -> None:
        self.brain.remember("Atul lives in Jaipur.")
        second = self.brain.remember("Atul now lives in Bangalore.")
        self.assertEqual(second["superseded_count"], 1)
        self.assertEqual(self.brain.stats()["active_neurons"], 1)
        self.assertIn("Bangalore", self.brain.recall("Where does Atul live now?")["answer"])

    def test_now_lives_in_then_lives_in(self) -> None:
        self.brain.remember("Atul now lives in Bangalore.")
        second = self.brain.remember("Atul lives in Jaipur.")
        self.assertEqual(second["superseded_count"], 1)
        self.assertEqual(self.brain.stats()["active_neurons"], 1)

    def test_the_before_question_still_reaches_the_superseded_fact(self) -> None:
        self.brain.remember("Atul lives in Jaipur.")
        self.brain.remember("Atul now lives in Bangalore.")
        self.assertIn("Jaipur", self.brain.recall("Where did Atul live before?")["answer"])


if __name__ == "__main__":
    unittest.main()
