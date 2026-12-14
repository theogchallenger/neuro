"""Unit tests for the Multi-Neuron DigitalBrain."""

import tempfile
import unittest
from pathlib import Path

from brain_memory import CallableEmbedder, DigitalBrain


def _toy_embed(text: str):
    t = text.lower()
    if "devfest" in t or "conference" in t:
        return [1.0, 0.1, 0.0, 0.0]
    if "jaipur" in t:
        return [0.2, 1.0, 0.0, 0.0]
    if "mumbai" in t:
        return [0.0, 0.9, 0.4, 0.0]
    if "guitar" in t:
        return [0.0, 0.0, 1.0, 0.0]
    return [0.0, 0.0, 0.0, 1.0]


class TestDigitalBrain(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = str(Path(self.tmp_dir.name) / "test_brain.db")
        self.brain = DigitalBrain(
            embedder=CallableEmbedder(_toy_embed),
            db_path=self.db_path,
            top_k=2,
            fire_threshold=0.4,
        )

    def tearDown(self) -> None:
        self.brain.close()
        self.tmp_dir.cleanup()

    def test_spreading_activation_and_kwta_suppression(self) -> None:
        self.brain.remember("city", "User lives in Jaipur.", slot="city", baseline_sim=0.0)
        self.brain.remember(
            "devfest",
            "User is researching DevFest.",
            link_to=["city"],
            baseline_sim=0.0,
        )
        self.brain.remember("guitar", "User asked about guitar.", baseline_sim=0.0)
        self.brain.remember("coffee", "User likes coffee.", baseline_sim=0.0)

        # Query mentions ONLY 'conference' -> devfest fires -> wakes 'city' via synapse!
        res = self.brain.think("any upcoming conference?")
        active_ids = [n.neuron_id for n in res.active_neurons]
        self.assertIn("devfest", active_ids)
        self.assertIn("city", active_ids)
        self.assertNotIn("guitar", active_ids)
        self.assertNotIn("coffee", active_ids)
        self.assertEqual(res.suppressed_count, 2)

    def test_slot_superseding_replaces_old_fact(self) -> None:
        self.brain.remember("city_old", "User lives in Jaipur.", seed_text="jaipur", slot="city", baseline_sim=0.0)
        self.brain.remember("city_new", "User lives in Mumbai.", seed_text="mumbai", slot="city", baseline_sim=0.0)

        res = self.brain.think("jaipur or mumbai")
        active_ids = [n.neuron_id for n in res.active_neurons]
        self.assertNotIn("city_old", active_ids)
        self.assertIn("city_new", active_ids)

    def test_inhibitory_synapse_suppresses_conflicting_neuron(self) -> None:
        n_music = self.brain.remember("music_fest", "Music festival in Goa.", seed_text="conference", baseline_sim=0.0)
        n_tech = self.brain.remember("tech_conf", "DevFest tech conference.", seed_text="devfest", baseline_sim=0.0)
        # Tech conference actively inhibits music_fest.
        n_tech.wire_to("music_fest", boost=-0.7)
        self.brain._save_neuron(n_tech)

        res = self.brain.think("devfest conference")
        active_ids = [n.neuron_id for n in res.active_neurons]
        self.assertIn("tech_conf", active_ids)
        self.assertNotIn("music_fest", active_ids)

    def test_autonomous_absorb_learns_updates_and_ignores_chatter(self) -> None:
        class FakeLLM:
            def complete(self, _sys: str, usr: str, json_mode: bool = False):
                class Resp:
                    def __init__(self, text: str):
                        self.text = text

                if "how are you" in usr.lower():
                    return Resp('{"save": false}')
                if "mumbai" in usr.lower():
                    return Resp(
                        '{"save": true, "neuron_id": "city_mumbai", '
                        '"content": "User lives in Mumbai.", "slot": "city", "link_to": []}'
                    )
                return Resp(
                    '{"save": true, "neuron_id": "city_jaipur", '
                    '"content": "User lives in Jaipur.", "slot": "city", "link_to": []}'
                )

        llm = FakeLLM()
        self.assertIsNone(self.brain.absorb("hi how are you?", llm))

        n1 = self.brain.absorb("I live in jaipur", llm)
        self.assertIsNotNone(n1)
        n2 = self.brain.absorb("I moved to mumbai", llm)
        self.assertIsNotNone(n2)

        res = self.brain.think("jaipur or mumbai")
        active_ids = [n.neuron_id for n in res.active_neurons]
        self.assertNotIn("city_jaipur", active_ids)
        self.assertIn("city_mumbai", active_ids)


if __name__ == "__main__":
    unittest.main()
