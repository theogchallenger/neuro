"""Unit tests for v0.6.0 unified NeuroBrain (Problems 27, 29, 30)."""
import os
import stat
import tempfile
import unittest

from brain_memory.neuro_brain import (
    AutoMemoryMiddleware,
    BennaFusiPlasticity,
    DeltaFastWeights,
    NeuroBrain,
)


class TestV060NeuroBrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.brain = NeuroBrain(plastic_mode=True)

    def test_unified_and_neural_recall_basic(self):
        cid = "v060_basic"
        self.brain.clear(cid)
        self.assertTrue(self.brain.learn("My name is Atul Singh", conv_id=cid))
        self.assertTrue(self.brain.learn("Team Alpha switched from Slack to Teams.", conv_id=cid))
        self.assertTrue(self.brain.learn("I use AntiGravity for coding purposes only.", conv_id=cid))

        best, top_p, conf, sig = self.brain.recall(
            "What chat app does Team Alpha use now?", conv_id=cid, thresh=0.45, mode="unified"
        )
        self.assertIsNotNone(best)
        self.assertIn("Teams", best)
        self.assertGreaterEqual(conf, 0.45)
        self.assertIn("ca3", sig)
        self.assertIn("maxsim", sig)
        self.assertIn("pfc", sig)

        # Pure neural mode (zero 0.5.0 rules) bridges zero-word-overlap query
        _, n_top, _, _ = self.brain.recall("Who am I?", conv_id=cid, thresh=0.0, mode="neural")
        self.assertTrue(n_top)
        self.assertIn("Atul Singh", n_top[0]["text"])
        self.brain.clear(cid)

    def test_problem27_benna_fusi_context_dispersion_and_persistence(self):
        base_df = {"the": 100000, "caroline": 10}
        p = BennaFusiPlasticity(base_df, base_n=150000)

        # Speaker name repeated 50x inside ONE single context must only consolidate ONCE
        imp_before = p.importance("caroline")
        for _ in range(50):
            p.observe_document({"caroline", "talked"}, context_id="single_chat")
        imp_after = p.importance("caroline")
        self.assertAlmostEqual(imp_before, imp_after, delta=0.01)

        # Brand-new domain filler ('zenva' x40) vs rare ('kestrel' x1)
        for _ in range(40):
            p.observe_document({"zenva", "sync"}, context_id="new_domain")
        p.observe_document({"zenva", "kestrel", "9443"}, context_id="new_domain")
        z_imp = p.habit_importance("zenva")
        k_imp = p.habit_importance("kestrel")
        self.assertGreater(k_imp, z_imp)

        with tempfile.TemporaryDirectory() as tmp:
            sp = os.path.join(tmp, "plastic.json")
            p.save(sp)
            p2 = BennaFusiPlasticity(base_df, base_n=150000)
            self.assertTrue(p2.load(sp))
            self.assertAlmostEqual(p2.habit_importance("zenva"), z_imp, places=6)
            self.assertAlmostEqual(p2.habit_importance("kestrel"), k_imp, places=6)

    def test_problem29_autonomous_importance_filter_and_persistence(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_p = os.path.join(tmp, "s.json")
            log_p = os.path.join(tmp, "m.jsonl")
            ev_p = os.path.join(tmp, "e.jsonl")
            mw = AutoMemoryMiddleware(
                brain=self.brain,
                state_path=state_p,
                log_path=log_p,
                events_path=ev_p,
                thresh=0.65,
            )
            cid = "v060_auto"
            self.brain.clear(cid)

            # Low-surprise filler skipped automatically (zero hardcoded greeting lists!)
            self.assertFalse(mw.after_turn("hi", conv_id=cid)["saved"])
            self.assertFalse(mw.after_turn("ok cool sounds good", conv_id=cid)["saved"])
            self.assertFalse(mw.after_turn("thanks a lot", conv_id=cid)["saved"])

            # Important facts auto-saved
            self.assertTrue(mw.after_turn("Team Alpha backend server runs on port 9443 now.", conv_id=cid)["saved"])
            # Duplicate repeat skipped
            dup_res = mw.after_turn("Team Alpha backend server runs on port 9443 now.", conv_id=cid)
            self.assertFalse(dup_res["saved"])
            self.assertEqual(dup_res["reason"], "duplicate")

            # Question not saved (no echo pollution), auto-recalls instead
            q_res = mw.process_turn("Which port does Team Alpha backend server run on?", conv_id=cid)
            self.assertFalse(q_res["save"]["saved"])
            self.assertFalse(q_res["recall"]["abstained"])
            self.assertIn("9443", q_res["recall"]["recalled"])

            # Unknown query abstains cleanly
            unk = mw.before_turn("What is the WiFi password for Stride School?", conv_id=cid)
            self.assertTrue(unk["abstained"])

            # Event log is owner-only (0600)
            self.assertEqual(stat.S_IMODE(os.stat(ev_p).st_mode), 0o600)
            self.brain.clear(cid)

    def test_problem30_delta_fast_weights_overwrite_and_surprise_gate(self):
        cid = "v060_delta"
        self.brain.clear(cid)
        q = "What chat app does Team Alpha use?"
        m_old = "Team Alpha uses Slack for chat."
        m_new = "Team Alpha switched to Teams for chat."

        # Use an isolated DeltaFastWeights instance so shared class brain stays clean
        dfw = DeltaFastWeights(dim=self.brain.cortex.shared.out_dim)
        kq = self.brain.cortex.shared.encode(q)
        vo = self.brain.cortex.shared.encode(m_old)
        vn = self.brain.cortex.shared.encode(m_new)

        for _ in range(4):
            dfw.learn_pair(kq, vo, reward=1.0)
        # Repeated known pair triggers low surprise skip
        rep = dfw.learn_pair(kq, vo, reward=1.0)
        self.assertFalse(rep["updated"])

        # Delta overwrite: Slack -> Teams
        for _ in range(5):
            dfw.learn_pair(kq, vn, reward=1.0)
        q_after = dfw.apply(kq)
        self.assertGreater(float(q_after @ vn), float(q_after @ vo))

        with tempfile.TemporaryDirectory() as tmp:
            fp = os.path.join(tmp, "delta.npz")
            dfw.save(fp)
            dfw2 = DeltaFastWeights(dim=dfw.dim)
            self.assertTrue(dfw2.load(fp))
            self.assertAlmostEqual(float(dfw2.apply(kq) @ vn), float(q_after @ vn), places=6)


if __name__ == "__main__":
    unittest.main()
