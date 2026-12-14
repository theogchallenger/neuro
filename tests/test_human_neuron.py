"""Deterministic unit tests for HumanCorticalNeuron & HumanBrain (v3)."""

import os
import tempfile
import unittest

from brain_memory import (
    CallableEmbedder,
    HumanBrain,
    HumanCorticalNeuron,
    RunningMeanCenterer,
)


def _toy_embed(text: str) -> list[float]:
    lower = text.lower()
    return [
        1.0 if any(k in lower for k in ("python", "code", "pytest", "bug")) else 0.0,
        1.0 if any(k in lower for k in ("biryani", "food", "pune", "dinner", "bangalore", "live")) else 0.0,
        1.0 if any(k in lower for k in ("research", "plan", "neuron")) else 0.0,
        1.0 if any(k in lower for k in ("rm -rf", "drop table", "delete")) else 0.0,
        0.2,  # shared baseline bias to test RunningMeanCenterer anisotropy removal
    ]


class TestHumanCorticalNeuron(unittest.TestCase):
    def test_running_mean_centerer_removes_shared_bias(self):
        c = RunningMeanCenterer(warmup=2)
        c.center([1.0, 0.0, 0.0, 0.5])
        v2 = c.center([0.0, 1.0, 0.0, 0.5])
        self.assertLess(v2[3], 0.3)

    def test_dcaap_xor_abstains_on_conflicting_rules(self):
        n = HumanCorticalNeuron("n1")
        n.learn([1.0, 0.0, 0.0, 0.0], context_tag="coding", outcome=1.0)
        n.learn([0.0, 1.0, 0.0, 0.0], context_tag="food", outcome=1.0)
        # Single pathway fires cleanly
        r_single = n.receive([1.0, 0.0, 0.0, 0.0], context_tag="coding")
        self.assertTrue(r_single.fired)
        # Conflicting simultaneous pathways trigger dCaAP depolarization block -> abstain
        r_conflict = n.receive([0.707, 0.707, 0.0, 0.0], context_tag="general")
        self.assertFalse(r_conflict.fired)
        self.assertTrue(r_conflict.abstained)
        self.assertTrue(r_conflict.conflict_detected)

    def test_btsp_repulsion_and_kibra_surgical_erasure(self):
        n = HumanCorticalNeuron("n2")
        res1 = n.learn([1.0, 0.0, 0.0, 0.0], context_tag="ctx_a")
        n.learn([1.0, 0.0, 0.0, 0.0], context_tag="ctx_a")  # 2nd confirmation -> KIBRA lock
        b_id = res1["branch_id"]
        branch = next(b for b in n.branches if b.branch_id == b_id)
        self.assertTrue(branch.kibra_locked)
        self.assertEqual(branch.nmda_subunit, "GluN2A")

        # Surgical zeta-stat erasure removes only that branch
        self.assertTrue(n.erase_branch(b_id))
        self.assertFalse(any(b.branch_id == b_id for b in n.branches))

    def test_chandelier_veto_and_m_current_fatigue_with_ach_lift(self):
        n = HumanCorticalNeuron("n3")
        n.learn([1.0, 0.0, 0.0, 0.0], context_tag="coding")

        # Repeated identical firing builds M-current fatigue
        r1 = n.receive([1.0, 0.0, 0.0, 0.0], context_tag="coding", ach_novelty=0.0)
        self.assertTrue(r1.fired)
        for _ in range(4):
            n.receive([1.0, 0.0, 0.0, 0.0], context_tag="coding", ach_novelty=0.0)
        fatigued = n.m_current
        self.assertGreater(fatigued, 0.3)

        # ACh novelty lifts M-current brake
        r_novel = n.receive([1.0, 0.0, 0.0, 0.0], context_tag="coding", ach_novelty=1.0)
        self.assertLess(r_novel.m_brake, fatigued)

        # Chandelier AIS veto blocks output unconditionally
        n.chandelier_veto = True
        r_veto = n.receive([1.0, 0.0, 0.0, 0.0], context_tag="coding")
        self.assertTrue(r_veto.vetoed)
        self.assertFalse(r_veto.fired)

    def test_glial_d_serine_c1q_and_tnf_alpha_sleep(self):
        n = HumanCorticalNeuron("n4")
        denied = n.learn([1.0, 0.0, 0.0, 0.0], context_tag="coding", d_serine=False)
        self.assertFalse(denied["updated"])

        n.learn([1.0, 0.0, 0.0, 0.0], context_tag="coding", d_serine=True)
        # Negative outcome marks branch with Calcineurin LTD_ERASE
        n.learn([1.0, 0.0, 0.0, 0.0], context_tag="coding", outcome=-1.0)
        sleep_rep = n.sleep_consolidate()
        self.assertEqual(len(sleep_rep["c1q_pruned_branches"]), 1)

        # TNF-alpha rescue after chronic inactivity
        n.learn([0.0, 1.0, 0.0, 0.0], context_tag="food", d_serine=True)
        n.inactivity_cycles = 6
        rescue_rep = n.sleep_consolidate()
        self.assertTrue(rescue_rep["tnf_alpha_rescued"])


class TestHumanBrain(unittest.TestCase):
    def test_trn_ven_boundary_preplay_and_lc_reset(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.add_constraint("research_only")
        brain.learn("Use pytest for python code", context_tag="coding")

        # TRN filters empty/noise
        noise = brain.wake("  ")
        self.assertFalse(noise.trn_passed)

        # Preplay + pre-SMA->dACC blocks edit_code under research_only
        pre = brain.preplay_action("edit_code")
        self.assertFalse(pre["allowed"])
        self.assertTrue(pre["iern_fired"])
        self.assertEqual(pre["verification_budget"], 3)

        # VEN fast-lane flags destructive command
        risk = brain.wake("Please run rm -rf on the folder", context_tag="coding")
        self.assertTrue(risk.ven_risk_flagged)

        # Boundary Cell splits episode on topic change + LC-NE reset clears latches
        food = brain.wake("Where is good biryani in Pune?", context_tag="food", rule_shift=True)
        self.assertTrue(food.boundary_fired)
        self.assertTrue(food.lc_network_reset)

    def test_slot_superseding_and_sqlite_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "brain.db")
            brain1 = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            brain1.add_constraint("research_only")
            first = brain1.learn("I live in Pune", context_tag="fact", slot="user_city")
            self.assertEqual(first["superseded_count"], 0)
            brain1.learn("I love eating biryani", context_tag="food")
            second = brain1.learn("I moved to Bangalore", context_tag="fact", slot="user_city")
            self.assertEqual(second["superseded_count"], 1)

            # Reload from SQLite into a brand-new HumanBrain instance
            brain2 = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            self.assertEqual(brain2._learn_seq, 3)
            self.assertIn("research_only", brain2.active_constraints)

            res = brain2.wake("Where do I live? Pune?")
            recalled_texts = [f.recalled_payload for f in res.fired_neurons]
            self.assertNotIn("I live in Pune", recalled_texts)
            self.assertIn("I moved to Bangalore", recalled_texts)

            ctx = brain2.build_context(res)
            self.assertIn("I moved to Bangalore", ctx)
            self.assertNotIn("I live in Pune", ctx)

    def test_sleep_retains_active_memories_and_prunes_superseded(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "sleep.db")
            brain = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            brain.learn("I live in Pune", context_tag="fact", slot="city")
            brain.learn("I moved to Bangalore", context_tag="fact", slot="city")

            # First sleep must prune the superseded Pune branch, but retain Bangalore
            rep1 = brain.sleep_all()
            fact_rep = rep1["reports"]["cluster_fact"]
            self.assertEqual(len(fact_rep["c1q_pruned_branches"]), 1)
            self.assertEqual(fact_rep["remaining_active"], 1)

            # 10 more sleeps must NOT decay/erase the active KIBRA-locked memory
            for _ in range(10):
                rep = brain.sleep_all()
                self.assertEqual(rep["reports"]["cluster_fact"]["remaining_active"], 1)

            reloaded = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            res = reloaded.wake("Where do I live? pune")
            recalled = [f.recalled_payload for f in res.fired_neurons]
            self.assertIn("I moved to Bangalore", recalled)
            self.assertNotIn("I live in Pune", recalled)

    def test_wake_filters_low_similarity_noise_and_respects_top_k(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Empty brain should return NO_MATCH_SILENT
        empty_res = brain.wake("Where do I live?")
        self.assertEqual(empty_res.reason, "NO_MATCH_SILENT")
        self.assertEqual(brain.build_context(empty_res), "(No relevant memories found.)")

        brain.learn("Use pytest for python code", context_tag="coding")
        brain.learn("Write clean python bug fixes", context_tag="coding")
        brain.learn("Plan python research architecture", context_tag="coding")

        # Orthogonal query ("biryani" vs coding-only vectors) should be filtered by min_score
        unrelated = brain.wake("Where is good biryani?", min_score=0.18)
        self.assertEqual(unrelated.reason, "NO_MATCH_SILENT")
        self.assertEqual(len(unrelated.fired_neurons), 0)

        # top_k=2 limits recalled branches
        related = brain.wake("python code", top_k=2)
        self.assertEqual(len(related.fired_neurons), 2)

    def test_sparse_centroid_routing_and_neighbor_expansion(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Create 12 separate neuron clusters (10 noise + 1 target with 3 turns)
        for i in range(10):
            brain.learn(f"Biryani dinner #{i}", context_tag=f"food_{i}")
            brain.learn(f"Pune restaurant #{i}", context_tag=f"food_{i}")

        brain.learn("User asked about python testing", context_tag="coding_target")
        brain.learn("Use pytest with -v flag", context_tag="coding_target")
        brain.learn("Also check coverage report", context_tag="coding_target")

        res = brain.wake("pytest python", top_k=1, top_neurons=3)
        self.assertEqual(res.neurons_scanned, 3)
        # 11 centroid ops + 3 branches in target + 4 in 2 other neurons = ~18 < 23 all-to-all
        self.assertLess(res.similarity_ops, 20)
        self.assertEqual(res.fired_neurons[0].recalled_payload, "Use pytest with -v flag")

        ctx = brain.build_context(res, expand_neighbors=1)
        self.assertIn("User asked about python testing", ctx)
        self.assertIn("Use pytest with -v flag", ctx)
        self.assertIn("Also check coverage report", ctx)

    def test_pre_embedding_salience_gate_skips_chatter(self):
        embed_calls = 0

        def counting_embed(text: str) -> list[float]:
            nonlocal embed_calls
            embed_calls += 1
            return _toy_embed(text)

        brain = HumanBrain(CallableEmbedder(counting_embed))
        r1 = brain.learn("ok")
        r2 = brain.learn("Thank you!!")
        r3 = brain.learn("As an AI language model, I cannot do that.")
        self.assertFalse(r1["updated"])
        self.assertFalse(r2["updated"])
        self.assertFalse(r3["updated"])
        self.assertEqual(embed_calls, 0)

        r4 = brain.learn("I live in Bangalore", slot="city")
        self.assertTrue(r4["updated"])
        self.assertEqual(embed_calls, 1)

    def test_top1_abstention_gate_blocks_weak_noise(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("Use pytest for python code", context_tag="coding")
        # Weak overlap (~0.22) is >= 0.18 min_score but < 0.30 top-1 gate -> ABSTAINED_LOW_CONFIDENCE
        weak = brain.wake(
            "Tell me about dinner",
            raw_vec=[0.22, 0.95, 0.0, 0.0, 0.2],
            min_score=0.18,
            min_top1_score=0.30,
        )
        self.assertEqual(weak.reason, "ABSTAINED_LOW_CONFIDENCE")
        self.assertEqual(len(weak.fired_neurons), 0)

    def test_neuron_diversity_and_chronological_selective_context(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Session 1 has 4 distinct matching turns, Session 2 has 1 matching turn
        for topic in ("alpha", "beta", "gamma", "delta"):
            brain.learn(f"Python coding {topic} module", context_tag="sess1", event_date="2023/08/01")
        brain.learn("Python updated rule: use ruff", context_tag="sess2", event_date="2023/11/01")

        res = brain.wake("Python coding", top_k=3, max_per_neuron=2)
        nids = [f.neuron_id for f in res.fired_neurons]
        self.assertEqual(nids.count("cluster_sess1"), 2)
        self.assertIn("cluster_sess2", nids)

        # Chronological ordering puts sess2 update after sess1
        ctx = brain.build_context(res, expand_neighbors=0)
        self.assertLess(ctx.index("2023/08/01"), ctx.index("2023/11/01"))

    def test_write_time_dedup_and_auto_slot_reconsolidation(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        r1 = brain.learn("Use pytest for python code", context_tag="coding")
        r2 = brain.learn("Use pytest for python code!", context_tag="coding")
        self.assertEqual(r1["mode"], "STORED_TURN")
        self.assertEqual(r2["mode"], "RECONSOLIDATED_REINFORCE")
        self.assertEqual(len(brain.neurons["cluster_coding"]._active_branches()), 1)

        # Auto-slot reconsolidation without passing slot= manually
        a1 = brain.learn("I live in Pune right now", context_tag="s1")
        a2 = brain.learn("I moved to Bangalore last week", context_tag="s2")
        self.assertEqual(a1["superseded_count"], 0)
        self.assertEqual(a2["superseded_count"], 1)
        res = brain.wake("Where do I live? Pune?")
        self.assertEqual([f.recalled_payload for f in res.fired_neurons], ["I moved to Bangalore last week"])

    def test_hippocampal_entity_spreading_activation_and_transparency(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Bury a specific entity ("Star Wars") inside a neuron whose centroid is diluted by food turns
        for topic in ("biryani", "dosa", "samosa", "pasta"):
            brain.learn(f"Had {topic} for dinner in Pune", context_tag="mixed")
        brain.learn("Watched Star Wars Episode IV last night", context_tag="mixed")

        # Add 10 other food clusters so top_neurons=3 would miss "mixed" without entity activation
        for i in range(10):
            brain.learn(f"Biryani recipe #{i} in Pune", context_tag=f"other_{i}")

        res = brain.wake("Tell me about Star Wars", top_k=2, top_neurons=3, min_top1_score=0.0)
        self.assertIn("star wars", res.query_entities)
        self.assertTrue(any("Star Wars" in f.recalled_payload for f in res.fired_neurons))
        star_hit = next(f for f in res.fired_neurons if "Star Wars" in f.recalled_payload)
        self.assertIn("star wars", star_hit.activated_entities)

    def test_flyhash_sparse_binary_skip_saves_cosine_ops(self):
        import math
        # 32-dim deterministic pseudo-embeddings
        def vec32(seed_idx: int) -> list[float]:
            return [math.sin((seed_idx + 1) * (d + 1) * 0.7) for d in range(32)]

        brain = HumanBrain(CallableEmbedder(lambda t: vec32(hash(t) % 100)))
        for i in range(12):
            brain.learn(f"Memory item number {i}", context_tag=f"c{i}", raw_vec=vec32(i + 1))

        # Query matches c0 closely, while unrelated orthogonal clusters are filtered by FlyHash
        res_fly = brain.wake("Memory item", raw_vec=vec32(1), top_neurons=8, use_flyhash=True, min_fly_overlap=6)
        res_full = brain.wake("Memory item", raw_vec=vec32(1), top_neurons=8, use_flyhash=False)
        self.assertGreater(res_fly.flyhash_skipped, 0)
        self.assertLess(res_fly.similarity_ops, res_full.similarity_ops)
        self.assertEqual(res_fly.fired_neurons[0].recalled_payload, "Memory item number 0")

    def test_dg_specificity_gate_ach_mode_and_conflict_transparency(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # ACh switch: declarative statement -> ENCODING, question -> RETRIEVAL
        self.assertEqual(brain.classify_ach_mode("I live in Pune right now"), "ENCODING")
        self.assertEqual(brain.classify_ach_mode("Where do I live?"), "RETRIEVAL")

        # DG specificity gate: borderline match (~0.48) lacking proper entity "Violin" abstains
        brain.learn("I practiced Guitar every day for an hour", context_tag="music")
        dg_res = brain.wake(
            "How much time do I spend on Violin",
            raw_vec=[0.0, 0.0, 0.0, 0.0, 0.5],  # borderline drive ~0.48 with toy bias
            min_top1_score=0.40,
            dg_specificity=True,
        )
        # Borderline score (~0.514 < 0.56) lacking proper entity "Violin" -> ABSTAINED_DG_PATTERN_SEPARATION
        dg_res2 = brain.wake(
            "Tell me about Violin practice",
            raw_vec=[0.20, 0.0, 0.0, 0.0, 0.12],
            min_top1_score=0.40,
            dg_specificity=True,
        )
        self.assertEqual(dg_res2.reason, "ABSTAINED_DG_PATTERN_SEPARATION")
        self.assertEqual(len(dg_res2.fired_neurons), 0)

        # Conflict transparency when two branches share same slot (e.g. direct neuron insert)
        b_city = HumanBrain(CallableEmbedder(_toy_embed))
        b_city.learn("I live in Pune", context_tag="s1", slot="user_city", event_date="2023/01")
        # Force an unsuperseded conflicting branch in another neuron
        n2 = b_city._get_or_spawn("cluster_s2", role="s2")
        from brain_memory.human_neuron import DendriticBranch
        n2.branches.append(
            DendriticBranch(
                branch_id=n2._alloc_id(),
                context_tag="s2",
                weights=_toy_embed("I live in Mumbai"),
                payload_text="I live in Mumbai",
                event_date="2023/09",
                distance=2.0,
                slot="user_city",
                kibra_locked=True,
            )
        )
        c_res = b_city.wake("Where do I live in Pune?", min_top1_score=0.0)
        self.assertTrue(any("CONFLICT(user_city)" in c for c in c_res.conflicts))

    def test_real_d_serine_stc_capture_and_homeostatic_scaling(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Real D-Serine gate denies learning when False
        denied = brain.learn("Use pytest for python code", context_tag="coding", d_serine=False)
        self.assertFalse(denied["updated"])
        self.assertEqual(denied["mode"], "DENIED_NO_D_SERINE")

        # STC: routine turn starts labile, then captures KIBRA lock when salient slot arrives in same neuron
        brain.learn("Mentioned coffee break at work", context_tag="fact")
        labile_branch = brain.neurons["cluster_fact"]._active_branches()[0]
        self.assertFalse(labile_branch.kibra_locked)

        brain.learn("I live in Bangalore", context_tag="fact", slot="city")
        self.assertTrue(labile_branch.kibra_locked)  # STC rescued it!
        for _ in range(8):
            brain.sleep_all()
        self.assertEqual(len(brain.neurons["cluster_fact"]._active_branches()), 2)

        # Real metabolic ATP & homeostatic firing rate updates on wake()
        n = brain.neurons["cluster_fact"]
        atp_before = n.atp
        fr_before = n.recent_firing_rate
        brain.wake("Where do I live in Bangalore?")
        self.assertLess(n.atp, atp_before)
        self.assertGreater(n.recent_firing_rate, fr_before)

    def test_real_m_current_sfa_and_cls_sleep_distillation(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("Okay, I'm interested in Spanish language exchange events", context_tag="ep1")
        rep = brain.sleep_all()
        self.assertEqual(rep["distilled_semantic"], 1)
        self.assertIn("neocortex_semantic", brain.neurons)
        neo_texts = [b.payload_text for b in brain.neurons["neocortex_semantic"]._active_branches()]
        self.assertTrue(any("[Semantic Memory]" in t and "Spanish" in t for t in neo_texts))

        # M-current Spike-Frequency Adaptation increases on repeated wake() and resets on sleep
        r1 = brain.wake("Spanish language exchange", min_top1_score=0.0)
        m_after_1 = brain.neurons["cluster_ep1"].m_current
        self.assertGreater(m_after_1, 0.0)
        r2 = brain.wake("Spanish language exchange", min_top1_score=0.0)
        self.assertGreater(brain.neurons["cluster_ep1"].m_current, m_after_1)
        self.assertGreater(r2.fired_neurons[0].m_brake, r1.fired_neurons[0].m_brake)
        brain.sleep_all()
        self.assertEqual(brain.neurons["cluster_ep1"].m_current, 0.0)

    def test_negative_outcome_ltd_erase_and_pv_standout_peak(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("Use pytest for python code", context_tag="coding")
        ltd = brain.learn("Use pytest for python code", context_tag="coding", outcome=-1.0)
        self.assertTrue(ltd["updated"])
        self.assertEqual(ltd["mode"], "LTD_ERASED")
        self.assertEqual(ltd["erased_count"], 1)
        res_after = brain.wake("pytest python")
        self.assertEqual(len(res_after.fired_neurons), 0)

        # PV Standout Peak suppresses flat uniform borderline noise [0.35, 0.34, 0.33, 0.32]
        b2 = HumanBrain(CallableEmbedder(_toy_embed))
        for i in range(4):
            b2.learn(
                f"Background chatter item {i} zebra",
                context_tag=f"bg{i}",
                raw_vec=[0.35 - 0.01 * i, 0.90, 0.0, 0.0, 0.0],
            )
        flat = b2.wake("unrelated query", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0], min_top1_score=0.30, dg_specificity=False)
        self.assertEqual(flat.reason, "ABSTAINED_LOW_CONFIDENCE")
        self.assertEqual(len(flat.fired_neurons), 0)

    def test_everyday_name_pet_slots_and_no_dup_cls(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("My name is Atul", context_tag="chat")
        brain.learn("My dog's name is Bruno", context_tag="chat")
        brain.learn("My dog's name is Max now", context_tag="chat")
        rep = brain.sleep_all()
        # Slotted facts are already canonical -> CLS does not duplicate them into neocortex_semantic
        self.assertEqual(rep["distilled_semantic"], 0)

        r_name = brain.wake("What is my name?", min_top1_score=0.0)
        self.assertEqual(r_name.fired_neurons[0].recalled_payload, "My name is Atul")
        r_pet = brain.wake("What is my dog's name?", min_top1_score=0.0)
        self.assertEqual(r_pet.fired_neurons[0].recalled_payload, "My dog's name is Max now")

    def test_generalized_favorite_allergy_relation_and_date_cues(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("My favorite color is blue", context_tag="prefs", event_date="2023/05/10")
        brain.learn("My favorite color is green now", context_tag="prefs", event_date="2023/11/02")
        brain.learn("I'm allergic to peanuts", context_tag="health", event_date="2023/08/15")
        brain.learn("My sister's name is Priya", context_tag="family", event_date="2023/08/20")

        self.assertEqual(
            brain.wake("What is my favorite color?", min_top1_score=0.0).fired_neurons[0].recalled_payload,
            "My favorite color is green now",
        )
        self.assertEqual(
            brain.wake("What am I allergic to?", min_top1_score=0.0).fired_neurons[0].recalled_payload,
            "I'm allergic to peanuts",
        )
        self.assertEqual(
            brain.wake("What is my sister's name?", min_top1_score=0.0).fired_neurons[0].recalled_payload,
            "My sister's name is Priya",
        )
        # Temporal date cue boosts August 2023 memory
        aug = brain.wake("What happened in August 2023?", min_top1_score=0.0)
        self.assertIn("2023/08", aug.fired_neurons[0].recalled_date)

    def test_predictive_surprise_atp_exhaustion_and_temporal_order_cues(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Predictive surprise: same entity "Bangalore" + high sim -> PREDICTED_REINFORCE
        v_blr = [0.0, 1.0, 0.0, 0.0, 0.2]
        v_blr2 = [0.0, 0.95, 0.42, 0.0, 0.2]  # cosine ~ 0.91 in [0.88, 0.94)
        r1 = brain.learn("Stay in Bangalore hotel", context_tag="travel", raw_vec=v_blr)
        r2 = brain.learn("Stay in Bangalore hotel today", context_tag="travel", raw_vec=v_blr2)
        self.assertEqual(r1["mode"], "STORED_TURN")
        self.assertEqual(r2["mode"], "PREDICTED_REINFORCE")
        self.assertEqual(len(brain.neurons["cluster_travel"]._active_branches()), 1)

        # Temporal order cues: originally vs currently
        brain.learn("Started Python coding alpha", context_tag="hist")
        brain.learn("Using Python coding beta", context_tag="hist")
        orig = brain.wake("What did I originally do with Python?", min_top1_score=0.0)
        self.assertEqual(orig.fired_neurons[0].recalled_payload, "Started Python coding alpha")
        curr = brain.wake("What am I currently doing with Python?", min_top1_score=0.0)
        self.assertEqual(curr.fired_neurons[0].recalled_payload, "Using Python coding beta")

        # ATP exhaustion gate: neuron with atp < 0.12 abstains until sleep_all() restores it
        hist_n = brain.neurons["cluster_hist"]
        hist_n.atp = 0.08
        exhausted = brain.wake("Python coding", min_top1_score=0.0)
        self.assertFalse(any(f.neuron_id == "cluster_hist" for f in exhausted.fired_neurons))
        self.assertTrue(any(v.reason == "ATP_EXHAUSTED" for v in exhausted.vetoed_neurons))
        brain.sleep_all()
        self.assertEqual(hist_n.atp, 1.0)
        restored = brain.wake("Python coding", min_top1_score=0.0)
        self.assertTrue(any(f.neuron_id == "cluster_hist" for f in restored.fired_neurons))

    def test_hebbian_dendritic_plasticity_and_inter_neuron_wiring(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "hebb.db")
            brain = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)

            # 1. Hebbian dendritic weight adaptation on reinforcement
            v1 = [1.0, 0.0, 0.0, 0.0, 0.2]
            v2 = [0.95, 0.35, 0.0, 0.0, 0.2]  # cos ~ 0.94
            brain.learn("Python backend testing setup", context_tag="n1", raw_vec=v1)
            w_before = list(brain.neurons["cluster_n1"]._active_branches()[0].weights)
            brain.learn("Python backend testing setup today", context_tag="n1", raw_vec=v2)
            w_after = brain.neurons["cluster_n1"]._active_branches()[0].weights
            self.assertNotEqual(w_before, w_after)

            # 2. Inter-neuron Hebbian wiring ("fire together, wire together") + SQLite persistence
            brain.learn("Pytest fixtures for python", context_tag="n2", raw_vec=v1)
            brain.wake("Python pytest setup", min_top1_score=0.0)
            self.assertGreater(brain.neurons["cluster_n1"].hebbian_links.get("cluster_n2", 0.0), 0.0)
            self.assertGreater(brain.neurons["cluster_n2"].hebbian_links.get("cluster_n1", 0.0), 0.0)

            brain._save_state()
            reloaded = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            self.assertGreater(reloaded.neurons["cluster_n1"].hebbian_links.get("cluster_n2", 0.0), 0.0)

    def test_rosehip_branch_shunt_vip_som_and_burst_hebbian_tuning(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("Python pytest runner setup", context_tag="dev")
        brain.learn("Python mypy type checker", context_tag="dev")
        n = brain.neurons["cluster_dev"]
        b0, b1 = n._active_branches()

        # Rosehip branch-level shunt suppresses b0 without silencing neuron/b1
        self.assertTrue(n.shunt_branch(b0.branch_id, True))
        res = brain.wake("Python", min_top1_score=0.0)
        recalled = [f.recalled_payload for f in res.fired_neurons]
        self.assertNotIn("Python pytest runner setup", recalled)
        self.assertIn("Python mypy type checker", recalled)

        # Online Hebbian burst tuning nudges b1 weights toward burst query vector
        w_before = list(b1.weights)
        q_vec = [0.95, 0.30, 0.0, 0.0, 0.2]
        brain.wake("Python mypy", raw_vec=q_vec, min_top1_score=0.0)
        self.assertNotEqual(b1.weights, w_before)

        # VIP -> SOM disinhibitory gate: weak non-burst/no-entity recall keeps neighbors closed
        b_som = HumanBrain(CallableEmbedder(_toy_embed))
        b_som.learn("Neighbor A", context_tag="s", raw_vec=[0.0, 1.0, 0.0, 0.0, 0.0])
        b_som.learn("Target B", context_tag="s", raw_vec=[0.45, 0.89, 0.0, 0.0, 0.0])
        r_weak = b_som.wake("unrelated", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0], min_top1_score=0.30, dg_specificity=False)
        ctx = b_som.build_context(r_weak, expand_neighbors=1)
        self.assertNotIn("Neighbor A", ctx)
        self.assertIn("Target B", ctx)

    def test_auto_rosehip_conflict_shunt_and_swr_sleep_replay(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # Two neurons with same role ("project") and locked memories -> SWR sleep replay wires them
        brain.learn("Python project alpha", context_tag="project", neuron_id="p1", slot="proj_a")
        brain.learn("Python project beta", context_tag="project", neuron_id="p2", slot="proj_b")
        rep = brain.sleep_all()
        self.assertGreaterEqual(rep["swr_replays"], 1)
        self.assertGreater(brain.neurons["p1"].hebbian_links.get("p2", 0.0), 0.0)

        # Auto-Rosehip shunting: when two unsuperseded branches conflict on user_city,
        # first wake() reports CONFLICT and shunts the older branch; second wake() is clean.
        b_conf = HumanBrain(CallableEmbedder(_toy_embed))
        b_conf.learn("I live in Pune", context_tag="s1", slot="user_city", event_date="2023/01")
        n2 = b_conf._get_or_spawn("cluster_s2", role="s2")
        from brain_memory.human_neuron import DendriticBranch
        n2.branches.append(
            DendriticBranch(
                branch_id=n2._alloc_id(),
                context_tag="s2",
                weights=_toy_embed("I live in Mumbai"),
                payload_text="I live in Mumbai",
                event_date="2023/09",
                distance=2.0,
                slot="user_city",
                kibra_locked=True,
            )
        )
        first = b_conf.wake("Where do I live in Pune?", min_top1_score=0.0)
        self.assertTrue(any("CONFLICT(user_city)" in c for c in first.conflicts))
        second = b_conf.wake("Where do I live in Pune?", min_top1_score=0.0)
        self.assertEqual(second.conflicts, [])
        self.assertEqual([f.recalled_payload for f in second.fired_neurons], ["I live in Mumbai"])

    def test_semantic_negation_reconsolidation_without_regex_slot(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # No hardcoded slot for "coffee" or "biryani" — change cue supersedes via entity + sim
        brain.learn("I eat Hyderabadi biryani every Friday", context_tag="habits")
        upd = brain.learn("I stopped eating biryani last month", context_tag="habits")
        self.assertEqual(upd["superseded_count"], 1)
        res = brain.wake("Do I eat biryani?", min_top1_score=0.0)
        self.assertEqual([f.recalled_payload for f in res.fired_neurons], ["I stopped eating biryani last month"])

    def test_retrieval_triggered_correction_hcn_and_astrocyte_regulator(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("User prefers dark mode for python IDE", context_tag="prefs")
        r1 = brain.wake("What IDE theme for python?", min_top1_score=0.0)
        self.assertEqual(r1.fired_neurons[0].recalled_payload, "User prefers dark mode for python IDE")

        # Retrieval-triggered correction erases the recalled trace and stores the new one
        corr = brain.correct_last_recall("User prefers light mode for python IDE", context_tag="prefs")
        self.assertEqual(corr["erased_last"], 1)
        r2 = brain.wake("What IDE theme for python?", min_top1_score=0.0)
        self.assertEqual([f.recalled_payload for f in r2.fired_neurons], ["User prefers light mode for python IDE"])

        # HCN compartmental gating: lower astro_stability attenuates distal recency boost
        n = brain.neurons["cluster_prefs"]
        n.astro_stability = 0.0
        scored_low_ih, _, _ = n.evaluate_branches(
            query_vec=_toy_embed("python"),
            total_seq=10,
            branch_entity_hits={},
        )
        n.astro_stability = 1.0
        scored_high_ih, _, _ = n.evaluate_branches(
            query_vec=_toy_embed("python"),
            total_seq=10,
            branch_entity_hits={},
        )
        self.assertGreater(scored_high_ih[0][0], scored_low_ih[0][0])

        # Astrocyte E/I EMA increases on abstention and decreases on clean recall
        ema_before = brain._astro_abstention_ema
        brain.wake("completely unrelated zebra", raw_vec=[0.0, 0.0, 1.0, 0.0, 0.0], min_top1_score=0.50)
        self.assertGreater(brain._astro_abstention_ema, ema_before)

    def test_pfc_working_memory_followup_and_episode_persistence(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = os.path.join(tmpdir, "pfc.db")
            brain = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            brain.learn("Use pytest for python testing", context_tag="coding")
            brain.learn("Biryani is great in Pune", context_tag="food")  # triggers boundary -> appends coding episode

            r1 = brain.wake("Tell me about python testing", min_top1_score=0.0)
            self.assertIn("pytest", r1.fired_neurons[0].recalled_payload)
            # Ambiguous follow-up expands via PFC working memory (_last_recalled)
            r2 = brain.wake("Tell me more about it", min_top1_score=0.0)
            self.assertIn("pytest", r2.fired_neurons[0].recalled_payload)

            reloaded = HumanBrain(CallableEmbedder(_toy_embed), db_path=db_path)
            self.assertGreaterEqual(len(reloaded.episodes), 1)

    def test_semantic_entity_diff_update_and_two_hop_bridging(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        # 1. Pure-semantic entity-diff update without hardcoded verb regex ("shifted" -> "Noida" to "Gurgaon")
        v1 = [0.0, 0.0, 1.0, 0.0, 0.2]
        v2 = [0.65, 0.0, 0.90, 0.0, 0.2]  # cos ~ 0.80 in [0.72, 0.88)
        brain.learn("Office branch is in Noida", context_tag="work", raw_vec=v1)
        upd = brain.learn("Office branch shifted to Gurgaon", context_tag="work", raw_vec=v2)
        self.assertEqual(upd["superseded_count"], 1)

        # 2. 2-Hop Hippocampal Bridging: query -> Session A ("Priya") -> Session B ("gift for Priya")
        b2 = HumanBrain(CallableEmbedder(_toy_embed))
        b2.learn("My sister is Priya", context_tag="sess_a", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0])
        b2.learn("Bought watch for Priya worth 200", context_tag="sess_b", raw_vec=[0.0, 1.0, 0.0, 0.0, 0.0])
        res = b2.wake("sister gift", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0], top_k=2, min_top1_score=0.0)
        recalled = [f.recalled_payload for f in res.fired_neurons]
        self.assertIn("My sister is Priya", recalled)
        self.assertIn("Bought watch for Priya worth 200", recalled)
        hop2_hit = next(f for f in res.fired_neurons if "200" in f.recalled_payload)
        self.assertIn("2hop:priya", hop2_hit.activated_entities)

    def test_multi_session_grouped_context_and_salient_compression(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn("[user | 2023/05/01] I spent $25 on bike chain. Can you give me tips?", context_tag="s1", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0])
        brain.learn("[user | 2023/05/02] I bought bike lights for $40. Any route ideas?", context_tag="s2", raw_vec=[0.95, 0.2, 0.0, 0.0, 0.0])
        res = brain.wake("How much total money did I spend on bike?", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0], min_top1_score=0.0)
        ctx = brain.build_context(res)
        self.assertIn("[Session 1: cluster_s1 | 2023/05/01]", ctx)
        self.assertIn("[Session 2: cluster_s2 | 2023/05/02]", ctx)
        self.assertIn("[u]", ctx)
        self.assertNotIn("[user | 2023/05/01]", ctx)
        self.assertIn("$25", ctx)
        self.assertIn("$40", ctx)
        self.assertNotIn("Any route ideas?", ctx)

    def test_same_session_additive_turns_not_superseded_and_multi_skips_neocortex(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        v_sw = [1.0, 0.0, 0.0, 0.0, 0.2]
        v_add = [0.70, 0.0, 0.85, 0.0, 0.2]  # cos ~ 0.80 in [0.72, 0.88)
        brain.learn(
            "I watched all the main Star Wars films in a week and a half",
            context_tag="s_sw", neuron_id="sess_sw", event_date="2023/05/25", raw_vec=v_sw,
        )
        upd = brain.learn(
            "I also added Star Wars, Rogue One, Solo, and Marvel to the list",
            context_tag="s_sw", neuron_id="sess_sw", event_date="2023/05/25", raw_vec=v_add,
        )
        self.assertEqual(upd["superseded_count"], 0)
        # Multi-session wake skips neocortex_semantic so episodic sessions aren't displaced
        brain.learn("I prefer dark roast coffee", context_tag="s_pref", neuron_id="sess_pref", raw_vec=[1.0, 0.1, 0.0, 0.0, 0.0])
        brain.sleep_all()
        res = brain.wake("How many weeks did it take to watch Star Wars?", raw_vec=v_sw, min_top1_score=0.0)
        self.assertNotIn("neocortex_semantic", [f.neuron_id for f in res.fired_neurons])

    def test_preference_distillation_with_question_and_recommendation_routing(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn(
            "[user | 2023/05/30] I prefer winding down by 9:30 pm before sleep. What else can I do?",
            context_tag="s_eve", neuron_id="sess_eve", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0],
        )
        brain.sleep_all()
        neo = brain.neurons.get("neocortex_semantic")
        self.assertIsNotNone(neo)
        self.assertTrue(any("9:30 pm" in b.payload_text for b in neo._active_branches()))
        res = brain.wake("Can you suggest some evening activities?", raw_vec=[0.35, 0.0, 0.0, 0.0, 0.93], min_top1_score=0.30)
        self.assertTrue(len(res.fired_neurons) >= 1)
        ctx = brain.build_context(res)
        self.assertIn("9:30 pm", ctx)

    def test_temporal_query_preserves_relative_cues_and_skips_neocortex(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        brain.learn(
            "[user | 2023/03/25] Can you suggest songs? By the way, I started playing my old keyboard today.",
            context_tag="s_t1", neuron_id="sess_t1", event_date="2023/03/25", raw_vec=[1.0, 0.0, 0.0, 0.0, 0.0],
        )
        brain.learn(
            "[user | 2023/03/31] I prefer acoustic music. I started playing bluegrass banjo today.",
            context_tag="s_t2", neuron_id="sess_t2", event_date="2023/03/31", raw_vec=[0.9, 0.2, 0.0, 0.0, 0.0],
        )
        brain.sleep_all()
        res = brain.wake("How many days passed between playing keyboard and banjo?", raw_vec=[0.95, 0.1, 0.0, 0.0, 0.0], min_top1_score=0.0)
        self.assertNotIn("neocortex_semantic", [f.neuron_id for f in res.fired_neurons])
        ctx = brain.build_context(res)
        self.assertIn("keyboard today", ctx)
        self.assertIn("banjo today", ctx)

    def test_long_turn_proposition_chunking_preserves_tail_facts(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        filler = "Here is general background advice about programming practices and code reviews. " * 10
        long_turn = f"[assistant | 2023/05/01] {filler} Finally, I recommend trying Ruby, Python, or PHP for your backend."
        self.assertGreater(len(long_turn), 800)
        res_learn = brain.learn(long_turn, context_tag="s_long", neuron_id="sess_long", event_date="2023/05/01")
        self.assertEqual(res_learn["mode"], "STORED_CHUNKED")
        self.assertGreaterEqual(res_learn["chunks"], 2)
        tail_branch = brain.neurons["sess_long"]._active_branches()[-1]
        self.assertTrue(tail_branch.payload_text.startswith("[assistant | 2023/05/01]"))
        self.assertIn("Ruby, Python, or PHP", tail_branch.payload_text)

    def test_pure_neuron_basal_apical_xor_and_three_factor_dopamine(self):
        neuron = HumanCorticalNeuron(neuron_id="pure_pyramidal")
        x_same = [1.0, 0.0, 0.0, 0.0]
        c_rule_a = [0.0, 1.0, 0.0, 0.0]
        c_rule_b = [0.0, 0.0, 1.0, 0.0]
        # Learn identical sensory input x under two distinct apical context vectors (zero regexes)
        neuron.learn(x_same, center_input=False, payload_text="action_A", context_vec=c_rule_a)
        neuron.learn(x_same, center_input=False, payload_text="action_B", context_vec=c_rule_b)
        res_a = neuron.receive(x_same, center_input=False, context_vec=c_rule_a)
        res_b = neuron.receive(x_same, center_input=False, context_vec=c_rule_b)
        self.assertTrue(res_a.fired and res_b.fired)
        self.assertEqual(res_a.recalled_payload, "action_A")
        self.assertEqual(res_b.recalled_payload, "action_B")
        # Delayed 3-factor dopamine plasticity updates only the recently active branch
        b_id = res_b.matched_branch
        before_ampa = next(b.trapped_ampa for b in neuron.branches if b.branch_id == b_id)
        dop = neuron.apply_dopamine(reward=1.0)
        after_ampa = next(b.trapped_ampa for b in neuron.branches if b.branch_id == b_id)
        self.assertGreaterEqual(dop["updated"], 1)
        self.assertGreater(after_ampa, before_ampa)

    def test_pure_neuron_predictive_error_consolidation_no_forgetting(self):
        neuron = HumanCorticalNeuron(neuron_id="pred_coder", max_branches=20)
        protos = [[1.0 if j == i else 0.0 for j in range(16)] for i in range(10)]
        for i, p in enumerate(protos):
            for _ in range(10):
                neuron.learn(p, center_input=False, payload_text=f"cluster_{i}")
        # Compresses 100 experiences into exactly 10 branches (zero redundant bloat)
        self.assertEqual(len(neuron._active_branches()), 10)
        # Zero prediction error on exact prototype; non-zero on orthogonal novel input
        r_known = neuron.receive(protos[0], center_input=False)
        self.assertEqual(r_known.prediction_error_norm, 0.0)
        novel = [1.0 if j == 15 else 0.0 for j in range(16)]
        r_novel = neuron.receive(novel, center_input=False)
        self.assertGreater(r_novel.prediction_error_norm, 0.9)

    def test_pure_neuron_stdp_sequence_order_sensitivity(self):
        neuron = HumanCorticalNeuron(neuron_id="stdp_seq", max_branches=16)
        x_a = [1.0, 0.0, 0.0, 0.0]
        x_c = [0.0, 1.0, 0.0, 0.0]
        x_b = [0.0, 0.0, 1.0, 0.0]
        # Sequence 1: A -> B => outcome AB
        neuron.learn(x_a, center_input=False, payload_text="A", stdp_sequence=True, now_ts=10.0)
        neuron.learn(x_b, center_input=False, payload_text="SEQ_AB", stdp_sequence=True, now_ts=12.0)
        # Sequence 2 (after gap): C -> B => outcome CB
        neuron.learn(x_c, center_input=False, payload_text="C", stdp_sequence=True, now_ts=500.0)
        neuron.learn(x_b, center_input=False, payload_text="SEQ_CB", stdp_sequence=True, now_ts=502.0)

        # Replay A then B -> recalls SEQ_AB
        neuron.receive(x_a, center_input=False, stdp_sequence=True, now_ts=1000.0, reset_latch=True)
        r_ab = neuron.receive(x_b, center_input=False, stdp_sequence=True, now_ts=1002.0)
        self.assertEqual(r_ab.recalled_payload, "SEQ_AB")

        # Replay C then B -> recalls SEQ_CB
        neuron.receive(x_c, center_input=False, stdp_sequence=True, now_ts=1500.0, reset_latch=True)
        r_cb = neuron.receive(x_b, center_input=False, stdp_sequence=True, now_ts=1502.0)
        self.assertEqual(r_cb.recalled_payload, "SEQ_CB")

    def test_brain_correction_triggers_dopamine_ltd_and_centroid_fly_mask(self):
        brain = HumanBrain(CallableEmbedder(_toy_embed))
        v1 = [1.0, 0.0, 0.0, 0.0, 0.0]
        brain.learn("User prefers tea", context_tag="prefs", neuron_id="n_p", raw_vec=v1)
        n = brain.neurons["n_p"]
        self.assertNotEqual(n.centroid_fly_mask, 0)
        r = brain.wake("tea", raw_vec=v1, min_top1_score=0.0)
        self.assertTrue(r.fired_neurons)
        bid = r.fired_neurons[0].matched_branch
        brain.correct_last_recall("User prefers coffee", context_tag="prefs")
        b_old = next(b for b in n.branches if b.branch_id == bid)
        self.assertTrue(b_old.superseded)
        self.assertEqual(b_old.pka_calcineurin_tag, "LTD_ERASE")

    def test_pure_cortical_layer_continual_learning_and_context_switch(self):
        from brain_memory import HumanCorticalLayer

        layer = HumanCorticalLayer(num_neurons=4, input_dim=8, k_active=1)
        x0 = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        x1 = [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        c_a = [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        c_b = [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]
        # Same sensory vector x0 mapped to col 0 under c_a and col 2 under c_b
        layer.train_step(x0, target_idx=0, context_vec=c_a, now_ts=10.0)
        layer.train_step(x0, target_idx=2, context_vec=c_b, now_ts=20.0)
        layer.train_step(x1, target_idx=1, context_vec=c_a, now_ts=30.0)
        layer.sleep()
        self.assertEqual(layer.predict(x0, context_vec=c_a, now_ts=100.0), 0)
        self.assertEqual(layer.predict(x0, context_vec=c_b, now_ts=200.0), 2)
        self.assertEqual(layer.predict(x1, context_vec=c_a, now_ts=300.0), 1)

    def test_biophysical_membrane_coincidence_and_kir2_noise_gate(self):
        neuron = HumanCorticalNeuron(neuron_id="bio_vm")
        x = [1.0, 0.0, 0.0, 0.0]
        neuron.learn(x, center_input=False)
        # Subthreshold pulses (gain_mv=14.0): 2 pulses 5 ms apart sum -> SPIKE
        neuron.membrane.reset(0.0)
        r1 = neuron.step_spiking(x, dt_ms=1.0, gain_mv=14.0, now_ms=1.0)
        r2 = neuron.step_spiking(x, dt_ms=5.0, gain_mv=14.0, now_ms=6.0)
        self.assertFalse(r1.spiked)
        self.assertTrue(r2.spiked)
        # Same 2 pulses 100 ms apart decay back to -70 mV -> SILENT
        neuron.membrane.reset(0.0)
        r3 = neuron.step_spiking(x, dt_ms=1.0, gain_mv=14.0, now_ms=1.0)
        r4 = neuron.step_spiking(x, dt_ms=100.0, gain_mv=14.0, now_ms=101.0)
        self.assertFalse(r3.spiked)
        self.assertFalse(r4.spiked)


if __name__ == "__main__":
    unittest.main()
