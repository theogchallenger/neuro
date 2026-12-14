"""Human-like L2/3 cortical neuron synthesizing 200 researched mechanisms."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .biophysics import MembraneDynamics, MembraneStepResult
from .embedder import RunningMeanCenterer, cosine_similarity, normalize


@dataclass
class DendriticBranch:
    """Single dendritic branch with molecular, structural, and metaplastic state."""

    branch_id: int
    context_tag: str
    weights: List[float]
    raw_weights: List[float] = field(default_factory=list)
    payload_text: str = ""
    event_date: str = ""
    distance: float = 1.0
    silent_filopodia: bool = False
    rab11_reserve: float = 0.70
    trapped_ampa: float = 0.30
    nmda_subunit: str = "GluN2B"
    kibra_locked: bool = False
    pkmzeta: float = 0.50
    pka_calcineurin_tag: str = "NEUTRAL"
    m6a_ready: bool = True
    c1q_tagged: bool = False
    superseded: bool = False
    shunted: bool = False
    slot: str = ""
    fly_mask: int = 0
    confirmations: int = 0
    apical_weights: List[float] = field(default_factory=list)
    eligibility: float = 0.0
    last_input: List[float] = field(default_factory=list)
    last_active_ts: float = field(default_factory=time.time)


@dataclass
class HumanFireResult:
    """Transparent X-Ray output of a HumanCorticalNeuron evaluation."""

    neuron_id: str
    fired: bool
    abstained: bool
    vetoed: bool
    kir2_state: str
    drive: float
    threshold: float
    matched_branch: Optional[int]
    conflict_detected: bool
    surprise: float
    burst_mode: bool
    d_serine_allowed: bool
    m_brake: float
    atp: float
    reason: str
    recalled_payload: str = ""
    recalled_date: str = ""
    activated_entities: List[str] = field(default_factory=list)
    prediction_error_norm: float = 0.0


class HumanCorticalNeuron:
    """Biophysically grounded Human L2/3 cortical neuron (v3)."""

    def __init__(
        self,
        neuron_id: str,
        role: str = "general",
        max_branches: int = 12,
        silent_reserve_slots: int = 3,
    ):
        self.neuron_id = neuron_id
        self.role = role
        self.max_branches = max_branches
        self.centerer = RunningMeanCenterer(warmup=8)
        self.branches: List[DendriticBranch] = []
        self.centroid: List[float] = []
        self.centroid_fly_mask: int = 0
        self.hebbian_links: Dict[str, float] = {}
        self.membrane = MembraneDynamics()
        self._next_branch_id = 0
        self._last_fire_vec: List[float] = []
        self._last_fire_ts: float = 0.0

        # Pre-allocate silent filopodia reserve (#101, #126 SRGAP2C)
        for _ in range(silent_reserve_slots):
            self.branches.append(
                DendriticBranch(
                    branch_id=self._alloc_id(),
                    context_tag="silent_reserve",
                    weights=[],
                    silent_filopodia=True,
                )
            )

        # Trigger zone & intrinsic homeostasis (#137 AIS, #156 Kir2, #144 M-current, #115 ATP)
        self.ais_length: float = 28.0
        self.ais_distance: float = 10.0
        self.kir2_state: str = "DOWN"
        self.m_current: float = 0.0
        self.atp: float = 1.0

        # Neuromodulatory & glial state (#88 Astrocyte, #154 D-Serine, #117 PNN, #143 Chandelier)
        self.astro_stability: float = 0.50
        self.d_serine_enabled: bool = True
        self.pnn_locked: bool = False
        self.chandelier_veto: bool = False
        self.inactivity_cycles: int = 0
        self.last_ts: float = time.time()
        self.recent_firing_rate: float = 0.25
        self._soma_sum: List[float] = []
        self._soma_count: int = 0
        self._baseline_sim: float = 0.0
        self._baseline_count: int = 0

    def _alloc_id(self) -> int:
        bid = self._next_branch_id
        self._next_branch_id += 1
        return bid

    @property
    def threshold(self) -> float:
        """#137 AIS structural threshold: longer/closer AIS lowers threshold."""
        raw = 0.42 + 0.015 * (self.ais_distance - 10.0) - 0.012 * (self.ais_length - 28.0)
        return round(max(0.22, min(0.85, raw)), 3)

    def _active_branches(self) -> List[DendriticBranch]:
        return [b for b in self.branches if not b.silent_filopodia and b.weights]

    def update_soma(self, vector: List[float]) -> None:
        """Accumulates true unnormalized arithmetic soma mean for noise-averaged column readout."""
        nx = normalize(vector)
        if not nx:
            return
        if not self._soma_sum or len(self._soma_sum) != len(nx):
            self._soma_sum = list(nx)
            self._soma_count = 1
        else:
            for i, val in enumerate(nx):
                self._soma_sum[i] += val
            self._soma_count += 1
        self.centroid = normalize(self._soma_sum)
        sim = cosine_similarity(nx, self.centroid)
        self._baseline_count += 1
        self._baseline_sim += (sim - self._baseline_sim) / self._baseline_count

    def update_centroid(self) -> None:
        """Maintains normalized soma centroid (true arithmetic sum if tracked, else mean of active branches)."""
        if self._soma_count > 0 and self._soma_sum:
            self.centroid = normalize(self._soma_sum)
            return
        active = [b.weights for b in self._active_branches() if not b.superseded]
        if not active:
            self.centroid = []
            return
        dim = len(active[0])
        mean = [0.0] * dim
        for w in active:
            if len(w) == dim:
                for i, val in enumerate(w):
                    mean[i] += val
        self.centroid = normalize(mean)

    def shunt_branch(self, branch_id: int, shunted: bool = True) -> bool:
        """Rosehip L1 interneuron branch-level inhibitory shunt without silencing the soma."""
        for b in self.branches:
            if b.branch_id == branch_id:
                b.shunted = shunted
                return True
        return False

    def record_fire(
        self,
        branch: DendriticBranch,
        burst: bool,
        query_vec: Optional[List[float]] = None,
    ) -> None:
        """Updates intrinsic neuron physiology after firing: Kir2 UP-state, M-current SFA, ATP, STC, and Hebbian tuning."""
        self.kir2_state = "UP"
        self.m_current = round(min(0.25, self.m_current + 0.06), 3)
        self.recent_firing_rate = round(min(1.0, 0.85 * self.recent_firing_rate + 0.15), 3)
        self.atp = round(max(0.0, self.atp - (0.04 if burst else 0.02)), 3)
        branch.confirmations += 1
        branch.kibra_locked = True
        branch.last_active_ts = time.time()
        # Online Hebbian receptive-field tuning on burst recall (adapts frozen embedder to user phrasing)
        if burst and query_vec and len(branch.weights) == len(query_vec):
            branch.weights = normalize([0.96 * w + 0.04 * q for w, q in zip(branch.weights, query_vec)])

    def evaluate_branches(
        self,
        query_vec: List[float],
        total_seq: int,
        branch_entity_hits: Dict[Tuple[str, int], List[str]],
        query_slot: str = "",
        date_cues: Optional[List[str]] = None,
        hebbian_boost: float = 0.0,
        prefer_earliest: bool = False,
        prefer_latest: bool = False,
        q_mask: int = 0,
        use_flyhash: bool = True,
        min_fly_overlap: int = 2,
        apply_flyhash: bool = False,
        min_score: float = 0.18,
    ) -> Tuple[List[Tuple[float, "HumanCorticalNeuron", DendriticBranch, List[str]]], int, int]:
        """Autonomous neuron evaluation: FlyHash filter, dendritic similarity, homeostasis, and SFA."""
        scored: List[Tuple[float, HumanCorticalNeuron, DendriticBranch, List[str]]] = []
        sim_ops = 0
        fly_skipped = 0
        homeostatic_penalty = 0.03 * max(0.0, self.recent_firing_rate - 0.50)
        sfa_brake = 0.08 * self.m_current
        h_boost = 0.05 * hebbian_boost

        for b in self._active_branches():
            if b.superseded or b.shunted:
                continue
            matched_ents = branch_entity_hits.get((self.neuron_id, b.branch_id), [])
            if apply_flyhash and use_flyhash and q_mask and b.fly_mask and not matched_ents:
                if bin(q_mask & b.fly_mask).count("1") < min_fly_overlap:
                    fly_skipped += 1
                    continue
            sim_ops += 1
            sim = cosine_similarity(query_vec, b.weights)
            if prefer_earliest:
                recency_boost = 0.06 * (1.0 - (b.distance / total_seq))
            elif prefer_latest:
                recency_boost = 0.08 * (b.distance / total_seq)
            else:
                recency_boost = 0.04 * (b.distance / total_seq)
            entity_boost = min(0.18, 0.06 * len(matched_ents))
            slot_boost = (
                0.25
                if (query_slot and b.slot == query_slot)
                else (-0.18 if (query_slot and b.slot and b.slot != query_slot) else 0.0)
            )
            date_boost = (
                0.08
                if (date_cues and b.event_date and any(dc in b.event_date for dc in date_cues))
                else 0.0
            )
            role_boost = 0.03 if b.payload_text.lstrip().startswith("[user") else 0.0
            # HCN (I_h) compartmental gating: separate proximal cue drive from distal context drive
            proximal_drive = sim + entity_boost + slot_boost + role_boost
            ih_gain = 0.65 + 0.35 * self.astro_stability
            distal_context = ih_gain * (recency_boost + date_boost + h_boost)
            total_score = (
                proximal_drive
                + distal_context
                - homeostatic_penalty
                - sfa_brake
            )
            if total_score >= min_score:
                scored.append((total_score, self, b, matched_ents))
        return scored, sim_ops, fly_skipped

    def _apply_cfc_decay(self, now_ts: float) -> None:
        """#93 Closed-form continuous-time decay for irregular chat intervals."""
        dt = max(0.0, now_ts - self.last_ts)
        self.last_ts = now_ts
        if dt > 0:
            decay = math.exp(-dt / 300.0)
            self.m_current *= decay
            self.atp = min(1.0, self.atp + 0.15 * (1.0 - decay))

    def _score_branch(
        self,
        vec: List[float],
        branch: DendriticBranch,
        context_tag: str,
        context_vec: Optional[List[float]] = None,
        nz_vec: Optional[List[Tuple[int, float]]] = None,
    ) -> float:
        """#84 VIP-SST-PV / #196 CR+ branch lock + L5 BAC apical-basal NMDA coincidence."""
        if nz_vec is not None and len(vec) == len(branch.weights):
            sim = max(0.0, sum(val * branch.weights[i] for i, val in nz_vec))
        else:
            sim = max(0.0, cosine_similarity(vec, branch.weights))
        # VIP/CR+ disinhibits matching context or global ('general') queries
        if context_tag == "general" or branch.context_tag in (context_tag, "general"):
            context_gate = 1.0
        else:
            context_gate = 0.72
        # Apical tuft context gating (no string regexes — pure dendritic vector coincidence)
        apical_bonus = 0.0
        if context_vec and branch.apical_weights and len(context_vec) == len(branch.apical_weights):
            apical_sim = cosine_similarity(context_vec, branch.apical_weights)
            if sim >= 0.35 and apical_sim >= 0.35:
                apical_bonus = 0.35 * sim * apical_sim  # Non-linear NMDA Ca2+ plateau spike
            elif apical_sim < 0.15:
                context_gate *= max(0.05, 0.15 + apical_sim)  # SST apical inhibition
        # #186 Synaptic Democracy scales gently without inflating unconfirmed noise
        democracy_gain = min(1.15, 0.85 + 0.30 * branch.trapped_ampa)
        return (sim * context_gate * democracy_gain) + apical_bonus

    def _detect_dcaap_conflict(
        self, scored: List[Tuple[DendriticBranch, float]], conflict_floor: float = 0.50
    ) -> bool:
        """#125 Human L2/3 dCaAP single-cell XOR: dampens when two distinct rules collide."""
        high = [(b, s) for b, s in scored if s >= conflict_floor]
        if len(high) < 2:
            return False
        top_b, top_s = high[0]
        second_b, second_s = high[1]
        # Distinct branches with close high activation = conflicting pathways
        return top_b.context_tag != second_b.context_tag and abs(top_s - second_s) <= 0.20

    def _adapt_ais(self, fired: bool) -> None:
        """#137 Homeostatic AIS migration."""
        self.recent_firing_rate = 0.8 * self.recent_firing_rate + 0.2 * (1.0 if fired else 0.0)
        if self.recent_firing_rate < 0.12:
            self.ais_length = min(38.0, self.ais_length + 1.5)
            self.ais_distance = max(5.0, self.ais_distance - 0.8)
        elif self.recent_firing_rate > 0.75:
            self.ais_length = max(18.0, self.ais_length - 1.5)
            self.ais_distance = min(20.0, self.ais_distance + 1.0)

    def receive(
        self,
        vector: List[float],
        context_tag: str = "general",
        now_ts: Optional[float] = None,
        ach_novelty: Optional[float] = None,
        reset_latch: bool = False,
        center_input: bool = True,
        threshold_override: Optional[float] = None,
        context_vec: Optional[List[float]] = None,
        stdp_sequence: bool = False,
        pool_top_k: int = 1,
        read_only: bool = False,
    ) -> HumanFireResult:
        """Evaluates incoming centered vector across human dendritic, glial, and AIS gates."""
        now = now_ts if now_ts is not None else time.time()
        if not read_only:
            self._apply_cfc_decay(now)

        if reset_latch and not read_only:
            self.kir2_state = "DOWN"
        eff_kir2 = "DOWN" if (reset_latch and read_only) else self.kir2_state

        if self.chandelier_veto:
            return HumanFireResult(
                neuron_id=self.neuron_id,
                fired=False,
                abstained=False,
                vetoed=True,
                kir2_state="DOWN",
                drive=0.0,
                threshold=self.threshold,
                matched_branch=None,
                conflict_detected=False,
                surprise=0.0,
                burst_mode=False,
                d_serine_allowed=self.d_serine_enabled,
                m_brake=round(self.m_current, 3),
                atp=round(self.atp, 3),
                reason="CHANDELIER_AIS_VETO",
            )

        centered = self.centerer.center(vector, update=False) if center_input else normalize(vector)
        active = self._active_branches()
        if not active:
            self.inactivity_cycles += 1
            return HumanFireResult(
                neuron_id=self.neuron_id,
                fired=False,
                abstained=True,
                vetoed=False,
                kir2_state=self.kir2_state,
                drive=0.0,
                threshold=self.threshold,
                matched_branch=None,
                conflict_detected=False,
                surprise=1.0,
                burst_mode=False,
                d_serine_allowed=self.d_serine_enabled,
                m_brake=round(self.m_current, 3),
                atp=round(self.atp, 3),
                reason="NO_ACTIVE_BRANCHES",
            )

        eff_ctx_vec = context_vec
        if eff_ctx_vec is None and stdp_sequence and self._last_fire_vec and (now - self._last_fire_ts) <= 120.0:
            eff_ctx_vec = self._last_fire_vec
        norm_ctx_vec = normalize(eff_ctx_vec) if eff_ctx_vec else None
        nz_vec = [(i, val) for i, val in enumerate(centered) if val != 0.0] if len(centered) >= 512 else None
        scored = [(b, self._score_branch(centered, b, context_tag, context_vec=norm_ctx_vec, nz_vec=nz_vec)) for b in active]
        scored.sort(key=lambda item: item[1], reverse=True)
        best_branch, best_score = scored[0]
        if pool_top_k > 1 and len(scored) > 1:
            top_vals = [s for _, s in scored[:pool_top_k]]
            best_score = sum(top_vals) / len(top_vals)
            if self.centroid and len(self.centroid) == len(centered):
                c_sim = max(0.0, sum(val * self.centroid[i] for i, val in nz_vec) if nz_vec is not None else cosine_similarity(centered, self.centroid))
                best_score = 0.15 * best_score + 0.85 * c_sim

        # Vector prediction-error surprise (Rao & Ballard orthogonal residual e = x - proj_w(x))
        if nz_vec is not None and len(centered) == len(best_branch.weights):
            proj = sum(val * best_branch.weights[i] for i, val in nz_vec)
            raw_sim = max(0.0, proj)
            pred_err_norm = round(math.sqrt(max(0.0, 1.0 - proj * proj)), 4)
        else:
            raw_sim = max(0.0, cosine_similarity(centered, best_branch.weights))
            proj = sum(x * w for x, w in zip(centered, best_branch.weights))
            err_vec = [x - proj * w for x, w in zip(centered, best_branch.weights)]
            pred_err_norm = round(math.sqrt(sum(e * e for e in err_vec)), 4)
        surprise = round(max(0.0, min(1.0, 1.0 - raw_sim)), 3)
        ach = surprise if ach_novelty is None else ach_novelty

        # #125 Human dCaAP single-cell XOR conflict abstention
        conflict = self._detect_dcaap_conflict(scored)
        if conflict:
            self.kir2_state = "DOWN"
            return HumanFireResult(
                neuron_id=self.neuron_id,
                fired=False,
                abstained=True,
                vetoed=False,
                kir2_state=self.kir2_state,
                drive=round(best_score, 3),
                threshold=self.threshold,
                matched_branch=best_branch.branch_id,
                conflict_detected=True,
                surprise=surprise,
                burst_mode=False,
                d_serine_allowed=self.d_serine_enabled,
                m_brake=round(self.m_current, 3),
                atp=round(self.atp, 3),
                reason="DCAAP_XOR_CONFLICT_ABSTAIN",
            )

        # #144 M-current fatigue lifted by ACh novelty; #156 Kir2 Down-state noise filter
        effective_m = self.m_current * (1.0 - 0.85 * ach)
        kir2_resistance = 0.08 if eff_kir2 == "DOWN" else -0.05
        net_drive = best_score - effective_m - kir2_resistance

        active_thr = self.threshold if threshold_override is None else threshold_override

        # #115 ATP metabolic gate (skipped during read_only inference)
        if not read_only and self.atp < 0.12:
            return HumanFireResult(
                neuron_id=self.neuron_id,
                fired=False,
                abstained=True,
                vetoed=False,
                kir2_state=self.kir2_state,
                drive=round(net_drive, 3),
                threshold=active_thr,
                matched_branch=best_branch.branch_id,
                conflict_detected=False,
                surprise=surprise,
                burst_mode=False,
                d_serine_allowed=self.d_serine_enabled,
                m_brake=round(effective_m, 3),
                atp=round(self.atp, 3),
                reason="ATP_EXHAUSTED",
            )

        fired = net_drive >= active_thr
        burst_mode = fired and (net_drive >= active_thr + 0.18)

        if fired:
            if not read_only:
                self.kir2_state = "UP"
                self.inactivity_cycles = 0
                best_branch.last_active_ts = now
                for br in active:
                    br.eligibility = round(br.eligibility * 0.65, 4)
                best_branch.eligibility = 1.0
                best_branch.last_input = list(centered)
                self._last_fire_vec = list(centered)
                self._last_fire_ts = now
                # #189 BK channel caps burst drain; #144 M-current builds on repetition
                atp_cost = 0.14 if burst_mode else 0.08
                self.atp = max(0.0, self.atp - atp_cost)
                self.m_current = min(0.60, self.m_current + 0.12)
            reason = "BURST_FIRED" if burst_mode else "SINGLE_SPIKE_FIRED"
        else:
            if not read_only:
                self.inactivity_cycles += 1
                self.atp = min(1.0, self.atp + 0.05)
            reason = "BELOW_THRESHOLD"

        if not read_only:
            self._adapt_ais(fired)
        return HumanFireResult(
            neuron_id=self.neuron_id,
            fired=fired,
            abstained=False,
            vetoed=False,
            kir2_state=self.kir2_state,
            drive=round(net_drive, 3),
            threshold=self.threshold,
            matched_branch=best_branch.branch_id if fired else None,
            conflict_detected=False,
            surprise=surprise,
            burst_mode=burst_mode,
            d_serine_allowed=self.d_serine_enabled,
            m_brake=round(effective_m, 3),
            atp=round(self.atp, 3),
            reason=reason,
            recalled_payload=best_branch.payload_text if fired else "",
            recalled_date=best_branch.event_date if fired else "",
            prediction_error_norm=pred_err_norm,
        )

    def learn(
        self,
        vector: List[float],
        context_tag: str = "general",
        outcome: float = 1.0,
        d_serine: Optional[bool] = None,
        center_input: bool = True,
        payload_text: str = "",
        event_date: str = "",
        context_vec: Optional[List[float]] = None,
        stdp_sequence: bool = False,
        now_ts: Optional[float] = None,
    ) -> Dict[str, object]:
        """Neuroplasticity engine: D-Serine gate, BTSP repulsion, KIBRA-PKMz, TET1/Rac1."""
        allowed = self.d_serine_enabled if d_serine is None else d_serine
        if not allowed:
            return {"updated": False, "reason": "NO_D_SERINE_PERMISSION"}
        if self.pnn_locked:
            return {"updated": False, "reason": "PNN_LOCKED"}

        now = now_ts if now_ts is not None else time.time()
        centered = self.centerer.center(vector, update=True) if center_input else normalize(vector)
        eff_ctx_vec = context_vec
        if eff_ctx_vec is None and stdp_sequence and self._last_fire_vec and (now - self._last_fire_ts) <= 120.0:
            eff_ctx_vec = self._last_fire_vec
        norm_ctx_vec = normalize(eff_ctx_vec) if eff_ctx_vec else []
        if stdp_sequence:
            self._last_fire_vec = list(centered)
            self._last_fire_ts = now
        active = self._active_branches()

        # Negative outcome: #183 TET1 extinction + #194 Rac1 interference dismantling + #200 Calcineurin
        if outcome < 0.0 and active:
            scored = sorted(
                ((b, cosine_similarity(centered, b.weights)) for b in active),
                key=lambda item: item[1],
                reverse=True,
            )
            target_b, sim = scored[0]
            if sim >= 0.45:
                target_b.pka_calcineurin_tag = "LTD_ERASE"
                target_b.trapped_ampa = round(max(0.05, target_b.trapped_ampa * 0.40), 3)
                target_b.pkmzeta = round(max(0.05, target_b.pkmzeta * 0.35), 3)
                target_b.kibra_locked = False
                return {"updated": True, "mode": "RAC1_TET1_LTD", "branch_id": target_b.branch_id}

        # Check matching branch in same context (#145 m6A spine-selective update)
        for b in active:
            apical_match = (
                not norm_ctx_vec
                or not b.apical_weights
                or cosine_similarity(norm_ctx_vec, b.apical_weights) >= 0.70
            )
            if b.context_tag == context_tag and apical_match and cosine_similarity(centered, b.weights) >= 0.78:
                lr = 0.25 if b.nmda_subunit == "GluN2B" else 0.12
                proj = sum(x * w for x, w in zip(centered, b.weights))
                err_vec = [x - proj * w for x, w in zip(centered, b.weights)]
                b.weights = normalize([w + lr * e for w, e in zip(b.weights, err_vec)])
                # #149 Rab11 reserve -> #153 PSD-95 trapped AMPA
                moved = min(0.15, b.rab11_reserve)
                b.rab11_reserve = round(b.rab11_reserve - moved, 3)
                b.trapped_ampa = round(min(1.0, b.trapped_ampa + moved), 3)
                b.confirmations += 1
                b.pka_calcineurin_tag = "LTP_CAPTURE"
                b.pkmzeta = round(min(1.0, b.pkmzeta + 0.20), 3)
                if b.confirmations >= 1:
                    b.kibra_locked = True  # #158 KIBRA-PKMz lock
                    b.nmda_subunit = "GluN2A"  # #173 Maturation
                b.last_active_ts = time.time()
                return {"updated": True, "mode": "M6A_LOCAL_LTP", "branch_id": b.branch_id, "kibra_locked": b.kibra_locked}

        # #157 BTSP one-shot repulsion against overlapping traces in other contexts
        new_weights = list(centered)
        for b in active:
            if b.context_tag != context_tag and cosine_similarity(new_weights, b.weights) >= 0.60:
                # Orthogonalize slightly (repulsion) so similar cross-context items don't collide
                proj = sum(x * w for x, w in zip(new_weights, b.weights))
                new_weights = normalize([x - 0.35 * proj * w for x, w in zip(new_weights, b.weights)])

        # Recruit a silent filopodium first (#101), or allocate new branch up to max_branches
        silent = [b for b in self.branches if b.silent_filopodia]
        if silent:
            slot = silent[0]
            slot.silent_filopodia = False
            slot.context_tag = context_tag
            slot.weights = new_weights
            slot.raw_weights = list(vector)
            slot.payload_text = payload_text
            slot.event_date = event_date
            slot.trapped_ampa = 0.45
            slot.rab11_reserve = 0.55
            slot.pka_calcineurin_tag = "LTP_CAPTURE"
            slot.apical_weights = list(norm_ctx_vec)
            slot.last_active_ts = time.time()
            return {"updated": True, "mode": "FILOPODIA_UNSILENCED_BTSP", "branch_id": slot.branch_id}

        if len(self.branches) < self.max_branches:
            new_b = DendriticBranch(
                branch_id=self._alloc_id(),
                context_tag=context_tag,
                weights=new_weights,
                raw_weights=list(vector),
                payload_text=payload_text,
                event_date=event_date,
                trapped_ampa=0.45,
                rab11_reserve=0.55,
                pka_calcineurin_tag="LTP_CAPTURE",
                apical_weights=list(norm_ctx_vec),
            )
            self.branches.append(new_b)
            return {"updated": True, "mode": "NEUROGENESIS_BRANCH_BTSP", "branch_id": new_b.branch_id}

        # Merge closest pair in same context before replacing, preventing catastrophic forgetting
        same_ctx = [b for b in active if b.context_tag == context_tag]
        if len(same_ctx) >= 2:
            best_pair = None
            best_pair_sim = 0.55
            for i in range(len(same_ctx)):
                for j in range(i + 1, len(same_ctx)):
                    s_ij = cosine_similarity(same_ctx[i].weights, same_ctx[j].weights)
                    if s_ij > best_pair_sim:
                        best_pair_sim = s_ij
                        best_pair = (same_ctx[i], same_ctx[j])
            if best_pair is not None:
                b_keep, b_drop = best_pair
                b_keep.weights = normalize([0.5 * a + 0.5 * b for a, b in zip(b_keep.weights, b_drop.weights)])
                b_keep.trapped_ampa = round(min(1.0, max(b_keep.trapped_ampa, b_drop.trapped_ampa) + 0.1), 3)
                b_keep.kibra_locked = True
                b_drop.context_tag = context_tag
                b_drop.weights = new_weights
                b_drop.raw_weights = list(vector)
                b_drop.payload_text = payload_text
                b_drop.event_date = event_date
                b_drop.trapped_ampa = 0.45
                b_drop.confirmations = 0
                b_drop.apical_weights = list(norm_ctx_vec)
                return {"updated": True, "mode": "MERGED_AND_RECRUITED", "branch_id": b_drop.branch_id}

        # Replace weakest non-KIBRA-locked branch
        unlocked = [b for b in active if not b.kibra_locked]
        if unlocked:
            victim = min(unlocked, key=lambda b: b.trapped_ampa)
            victim.context_tag = context_tag
            victim.weights = new_weights
            victim.trapped_ampa = 0.45
            victim.confirmations = 0
            victim.nmda_subunit = "GluN2B"
            return {"updated": True, "mode": "REPLACED_WEAK_BRANCH", "branch_id": victim.branch_id}

        return {"updated": False, "reason": "ALL_BRANCHES_KIBRA_LOCKED"}

    def apply_dopamine(self, reward: float, lr: float = 0.15) -> Dict[str, object]:
        """3-Factor Neo-Hebbian plasticity: delayed reward * eligibility trace updates active synapses."""
        if not self.d_serine_enabled or self.pnn_locked:
            return {"updated": 0, "reason": "GATED"}
        updated = 0
        for b in self._active_branches():
            if b.eligibility < 0.05 or not b.last_input or len(b.last_input) != len(b.weights):
                continue
            step = lr * abs(reward) * b.eligibility
            if reward > 0:
                b.weights = normalize([w + step * (x - w) for w, x in zip(b.weights, b.last_input)])
                b.trapped_ampa = round(min(1.0, b.trapped_ampa + 0.25 * reward * b.eligibility), 3)
                b.pkmzeta = round(min(1.0, b.pkmzeta + 0.10 * reward * b.eligibility), 3)
                if b.trapped_ampa >= 0.70:
                    b.kibra_locked = True
                b.pka_calcineurin_tag = "LTP_CAPTURE"
            elif reward < 0:
                if b.kibra_locked and reward > -1.0:
                    b.eligibility = 0.0
                    continue
                b.weights = normalize([w - step * (x - w) for w, x in zip(b.weights, b.last_input)])
                b.trapped_ampa = round(max(0.05, b.trapped_ampa - 0.25 * abs(reward) * b.eligibility), 3)
                b.kibra_locked = False
                b.pka_calcineurin_tag = "LTD_ERASE"
            b.eligibility = 0.0
            updated += 1
        return {"updated": updated, "reward": reward}

    def step_spiking(
        self,
        vector: List[float],
        dt_ms: float = 1.0,
        now_ms: Optional[float] = None,
        context_vec: Optional[List[float]] = None,
        ach_novelty: Optional[float] = None,
        gain_mv: float = 24.0,
    ) -> MembraneStepResult:
        """Continuous-time membrane integration driven by dendritic vector similarity."""
        active = self._active_branches()
        norm_x = normalize(vector)
        norm_ctx = normalize(context_vec) if context_vec else None
        best_drive = 0.0
        best_b = None
        for b in active:
            if b.superseded or b.shunted:
                continue
            d = self._score_branch(norm_x, b, "general", context_vec=norm_ctx)
            if d > best_drive:
                best_drive = d
                best_b = b
        surprise = max(0.0, min(1.0, 1.0 - best_drive)) if best_b else 1.0
        ach = surprise if ach_novelty is None else ach_novelty
        res = self.membrane.step(i_dend_mv=best_drive * gain_mv, dt_ms=dt_ms, ach_novelty=ach, now_ms=now_ms)
        self.kir2_state = res.kir2_state
        if res.spiked and best_b is not None:
            best_b.eligibility = 1.0
            best_b.last_input = list(norm_x)
        return res

    def erase_branch(self, branch_id: int) -> bool:
        """#158 Surgical zeta-stat erasure of a single branch without touching others."""
        for i, b in enumerate(self.branches):
            if b.branch_id == branch_id:
                self.branches.pop(i)
                return True
        return False

    def sleep_consolidate(self) -> Dict[str, object]:
        """#98/#130/#140/#158/#178/#199 Glial & sleep maintenance cycle."""
        pruned_ids: List[int] = []
        tnf_rescued = False

        # #199 Glial TNF-alpha upscaling if chronically inactive
        if self.inactivity_cycles >= 5:
            for b in self._active_branches():
                b.trapped_ampa = round(min(1.0, b.trapped_ampa * 1.35), 3)
            tnf_rescued = True
            self.inactivity_cycles = 0

        kept: List[DendriticBranch] = []
        for b in self.branches:
            if b.silent_filopodia:
                kept.append(b)
                continue
            # #158 KIBRA protects PKMzeta from turnover; #178 Homer1a downscales weak traces
            if b.kibra_locked:
                b.pkmzeta = max(0.80, b.pkmzeta)
            else:
                b.pkmzeta = round(b.pkmzeta * 0.72, 3)
                b.trapped_ampa = round(b.trapped_ampa * 0.85, 3)

            # #130 Microglia C1q prunes superseded, weak unanchored, or LTD-erased branches
            if b.superseded or (
                not b.kibra_locked
                and (b.trapped_ampa < 0.22 or b.pka_calcineurin_tag == "LTD_ERASE")
            ):
                b.c1q_tagged = True
                pruned_ids.append(b.branch_id)
            else:
                kept.append(b)

        self.branches = kept
        # Decay weak inter-neuron Hebbian links during sleep
        self.hebbian_links = {
            nid: round(w * 0.85, 3)
            for nid, w in self.hebbian_links.items()
            if w * 0.85 >= 0.10
        }
        self.update_centroid()
        # #140 Glymphatic flush resets accumulated fatigue & restores ATP
        self.m_current = 0.0
        self.atp = 1.0
        return {
            "c1q_pruned_branches": pruned_ids,
            "tnf_alpha_rescued": tnf_rescued,
            "remaining_active": len(self._active_branches()),
        }

    @staticmethod
    def dcaap_val_and_grad(
        current: float, thr: float = 0.15, peak: float = 0.55, sigma: float = 0.25
    ) -> Tuple[float, float]:
        """Gidon et al. (2020) non-monotonic human L2/3 dCaAP spike & local derivative."""
        if current <= thr:
            return 0.0, 0.0
        if current <= peak:
            span = max(1e-4, peak - thr)
            return (current - thr) / span, 1.0 / span
        diff = current - peak
        damp = math.exp(-(diff * diff) / (2.0 * sigma * sigma))
        return damp, damp * (-diff / (sigma * sigma))

    def dendritic_potential(
        self, vector: List[float], use_dcaap: bool = False, top_k: int = 3
    ) -> float:
        """Computes somatic prediction V_dend across active dendritic compartments."""
        active = self._active_branches()
        if not active:
            return 0.0
        nz = [(i, val) for i, val in enumerate(vector) if val != 0.0] if len(vector) >= 512 else None
        outs: List[float] = []
        for b in active:
            if len(b.weights) != len(vector):
                continue
            I_b = sum(val * b.weights[i] for i, val in nz) if nz is not None else sum(a * b_w for a, b_w in zip(vector, b.weights))
            if use_dcaap:
                val, _ = self.dcaap_val_and_grad(I_b)
            else:
                val = max(0.0, I_b)
            outs.append(val)
        if not outs:
            return 0.0
        outs.sort(reverse=True)
        k = min(top_k, len(outs))
        return sum(outs[:k]) / k

    def urbanczik_senn_step(
        self,
        vector: List[float],
        soma_target: float,
        lr: float = 0.20,
        beta: float = 4.0,
        use_dcaap: bool = False,
        top_k: int = 2,
    ) -> Dict[str, float]:
        """Urbanczik & Senn (2014) 3-factor cellular plasticity: delta_w ~ (S_soma - phi(V_dend)) * local_gate * x."""
        dim = len(vector)
        if not self._active_branches():
            self.branches = [b for b in self.branches if not b.silent_filopodia]
            for j in range(min(4, self.max_branches)):
                self.branches.append(
                    DendriticBranch(
                        branch_id=self._alloc_id(),
                        weights=[0.0] * dim,
                        context_tag="cellular",
                        trapped_ampa=0.5,
                        pkmzeta=0.5,
                        silent_filopodia=False,
                    )
                )
        active = self._active_branches()
        nz = [(i, val) for i, val in enumerate(vector) if val != 0.0]
        scored = []
        for b in active:
            if len(b.weights) != dim:
                b.weights = [0.0] * dim
            I_b = sum(val * b.weights[i] for i, val in nz)
            if use_dcaap:
                act, grad = self.dcaap_val_and_grad(I_b)
            else:
                act, grad = max(0.0, I_b), 1.0
            scored.append((I_b, act, grad, b))
        scored.sort(key=lambda item: item[0], reverse=True)
        top_acts = sorted((s[1] for s in scored), reverse=True)[: min(3, len(scored))]
        v_dend = sum(top_acts) / len(top_acts) if top_acts else 0.0
        z = beta * (v_dend - 0.25)
        phi = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        err = soma_target - phi
        for rank, (I_b, _, grad, b) in enumerate(scored[:top_k]):
            if b.kibra_locked:
                continue
            step = lr * err * grad / (rank + 1)
            for i, val in nz:
                b.weights[i] += step * val
        return {"v_dend": round(v_dend, 4), "phi": round(phi, 4), "error": round(err, 4)}
