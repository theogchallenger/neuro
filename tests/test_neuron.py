"""Unit tests for the Real Self-Learning DigitalNeuron."""

import unittest

from brain_memory import DigitalNeuron


class TestDigitalNeuron(unittest.TestCase):
    def test_blank_neuron_learns_and_fires_on_similar_meaning(self) -> None:
        n = DigitalNeuron(
            neuron_id="tech_conf",
            content="User likes tech conferences in Jaipur.",
            baseline_sim=0.0,
        )
        # Orthogonal-ish 3D vectors to simulate semantic space cleanly.
        v_devfest = [1.0, 0.0, 0.0]
        v_google_conf = [0.9, 0.4359, 0.0]  # ~0.90 cosine similarity
        v_guitar = [0.0, 0.0, 1.0]          # 0.00 cosine similarity

        # Blank neuron starts asleep.
        self.assertFalse(n.stimulate(v_google_conf).fired)

        # Teach it one example (no hardcoded keywords!).
        n.learn(v_devfest, reward=1.0)
        self.assertEqual(n.learn_count, 1)

        # Unrelated concept stays asleep.
        r_guitar = n.stimulate(v_guitar)
        self.assertFalse(r_guitar.fired)
        self.assertEqual(r_guitar.similarity, 0.0)

        # Similar concept fires!
        r_conf = n.stimulate(v_google_conf)
        self.assertTrue(r_conf.fired)
        self.assertGreaterEqual(r_conf.similarity, 0.85)
        self.assertEqual(r_conf.memory_output, "User likes tech conferences in Jaipur.")

    def test_negative_feedback_pushes_weights_away(self) -> None:
        n = DigitalNeuron(neuron_id="n1", content="Tech conferences", threshold=0.7, baseline_sim=0.0)
        v_tech = [1.0, 0.0, 0.0]
        v_music_fest = [0.75, 0.66, 0.0]

        n.learn(v_tech, reward=1.0)
        sim_before = n.stimulate(v_music_fest).similarity

        # User says: "No, I don't mean music festivals!"
        n.learn(v_music_fest, reward=-0.8, learning_rate=0.5)
        n.energy = 0.0
        sim_after = n.stimulate(v_music_fest).similarity
        self.assertLess(sim_after, sim_before)

    def test_hebbian_wiring_decay_and_serialization(self) -> None:
        n = DigitalNeuron(neuron_id="n1", content="DevFest Jaipur", weights=[1.0, 0.0])
        w1 = n.wire_to("jaipur", boost=0.2)
        w2 = n.wire_to("jaipur", boost=0.2)
        self.assertGreater(w2, w1)

        s_after = n.apply_decay(hours_elapsed=168.0)
        self.assertAlmostEqual(s_after, 0.5)

        restored = DigitalNeuron.from_dict(n.to_dict())
        self.assertEqual(restored.weights, n.weights)
        self.assertEqual(restored.synapses, n.synapses)


if __name__ == "__main__":
    unittest.main()
