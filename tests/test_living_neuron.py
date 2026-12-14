"""Unit tests for LivingNeuron v2 (FlyHash, Dopamine, Active Dendrites, BCM, TTT, STC)."""

import unittest

from brain_memory import DopamineSurpriseGate, FlyHash, LivingNeuron


class TestLivingNeuronV2(unittest.TestCase):
    def test_flyhash_produces_sparse_bits_and_preserves_overlap(self) -> None:
        fh = FlyHash(input_dim=16, expand_dim=64, top_k_bits=8, seed=7)
        v1 = [1.0, 0.5] + [0.0] * 14
        v2 = [0.95, 0.55] + [0.0] * 14
        v3 = [0.0] * 14 + [1.0, 0.5]

        b1, b2, b3 = fh.encode(v1), fh.encode(v2), fh.encode(v3)
        self.assertEqual(len(b1), 8)
        self.assertGreater(len(b1 & b2), len(b1 & b3))

    def test_dopamine_gate_blocks_chatter_at_zero_llm_cost(self) -> None:
        gate = DopamineSurpriseGate()
        s_hi, _ = gate.score("hey bro what is up lol")
        s_move, _ = gate.score("I shifted to Pune.")
        self.assertLess(s_hi, 0.2)
        self.assertGreater(s_move, 0.8)

    def test_active_dendrites_max_branch_and_bcm_sliding_threshold(self) -> None:
        n = LivingNeuron(neuron_id="city", content="User lives in Pune.", baseline_sim=0.0)
        v_pune = [1.0, 0.0, 0.0]
        v_home = [0.0, 1.0, 0.0]
        v_cats = [0.0, 0.0, 1.0]

        n.btsp_capture(v_pune)
        n.btsp_capture(v_home)
        self.assertEqual(len(n.basal_branches), 2)

        # Fires on branch 1 ('home') without needing 'Pune' in the query!
        r_home = n.stimulate(v_home)
        self.assertTrue(r_home.fired)
        self.assertEqual(r_home.best_branch_idx, 1)

        # Unrelated 'cats' stays asleep.
        n.energy = 0.0
        r_cats = n.stimulate(v_cats)
        self.assertFalse(r_cats.fired)

        # Repeated firing slides BCM threshold upward automatically.
        initial_theta = n.theta_m
        for _ in range(8):
            n.stimulate(v_pune)
        self.assertGreater(n.theta_m, initial_theta)

    def test_stc_weak_memory_rescue(self) -> None:
        n = LivingNeuron(neuron_id="aman", content="Cousin Aman is visiting.", baseline_sim=0.0)
        n.btsp_capture([1.0, 0.0], is_stc_temporary=True, ttl_seconds=60.0)
        self.assertTrue(n.stc_tagged)
        self.assertTrue(n.rescue_stc())
        self.assertFalse(n.stc_tagged)


if __name__ == "__main__":
    unittest.main()
