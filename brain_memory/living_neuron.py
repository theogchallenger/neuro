"""LivingNeuron v2: FlyHash + Active Dendrites + BCM Sliding Threshold + TTT/BTSP + STC."""

from dataclasses import dataclass, field
import math
import random
import re
import time
from typing import Dict, List, Optional, Set, Tuple

from .embedder import cosine_similarity, normalize


class FlyHash:
    """Fruit-fly olfactory circuit: expands 256-dim vector -> 512 Kenyon cells -> top-k sparse bits."""

    def __init__(self, input_dim: int = 256, expand_dim: int = 512, top_k_bits: int = 16, seed: int = 42):
        self.input_dim = input_dim
        self.expand_dim = expand_dim
        self.top_k_bits = top_k_bits
        rng = random.Random(seed)
        # Each Kenyon cell samples 16 random input dimensions (sparse connectivity).
        self._projections: List[List[Tuple[int, float]]] = [
            [(rng.randrange(input_dim), rng.choice((-1.0, 1.0))) for _ in range(min(16, input_dim))]
            for _ in range(expand_dim)
        ]

    def encode(self, vec: List[float]) -> Set[int]:
        """Return the top-k active bit indices (WTA sparse binary tag)."""
        if not vec or len(vec) != self.input_dim:
            return set()
        scores = []
        for idx, conns in enumerate(self._projections):
            val = sum(vec[d] * sign for d, sign in conns)
            scores.append((val, idx))
        scores.sort(reverse=True)
        return {idx for _, idx in scores[: self.top_k_bits]}


class DopamineSurpriseGate:
    """Zero-LLM local surprise detector: blocks trivial chatter at $0 cost."""

    _CHATTER_RE = re.compile(
        r"^(hi|hello|hey|yo|sup|ok|okay|thanks|thank you|cool|nice|lol|haha)[\s!.,?]*$",
        re.IGNORECASE,
    )
    _LOW_SIGNAL_PHRASES = ("what is up", "what's up", "how are you", "tell me a joke")
    _HIGH_SURPRISE_CUES = (
        "moved to", "shifted to", "switched", "not ", "no longer", "instead of",
        "prefer", "never", "always", "building", "using", "my name", "i live",
    )

    def score(self, text: str) -> Tuple[float, str]:
        cleaned = text.strip()
        lowered = cleaned.lower()
        if not cleaned or self._CHATTER_RE.match(cleaned) or any(p in lowered for p in self._LOW_SIGNAL_PHRASES):
            return 0.05, "routine_chatter"
        if any(cue in lowered for cue in self._HIGH_SURPRISE_CUES):
            return 0.92, "high_surprise_state_or_preference"
        if cleaned.endswith("?") and len(cleaned.split()) <= 10:
            return 0.15, "pure_query"
        return 0.45, "moderate_novelty"


@dataclass
class LivingFireResult:
    neuron_id: str
    fired: bool
    best_branch_idx: int
    raw_sim: float
    basal_charge: float
    apical_gain: float
    final_score: float
    theta_m: float
    memory_output: Optional[str] = None


@dataclass
class LivingNeuron:
    """Human-like digital neuron with Active Dendrites, BCM threshold, TTT/BTSP, and STC."""

    neuron_id: str
    content: str
    basal_branches: List[List[float]] = field(default_factory=list)
    apical_context: List[float] = field(default_factory=list)
    fly_bits: Set[int] = field(default_factory=set)
    synapses: Dict[str, float] = field(default_factory=dict)
    theta_m: float = 0.45  # BCM sliding threshold
    avg_activity: float = 0.2
    baseline_sim: float = 0.76
    energy: float = 0.0
    leak_rate: float = 0.25
    strength: float = 1.0
    stc_tagged: bool = False
    stc_expires_at: float = 0.0
    fire_count: int = 0
    rewire_count: int = 0
    last_fired_at: float = field(default_factory=time.time)

    def _sim_to_charge(self, sim: float) -> float:
        if 0.0 < self.baseline_sim < 1.0:
            charge = max(0.0, (sim - self.baseline_sim) / (1.0 - self.baseline_sim))
            return min(1.0, charge * 1.6)
        return max(0.0, sim)

    def stimulate(
        self,
        basal_vec: List[float],
        apical_vec: Optional[List[float]] = None,
        incoming_signal: float = 0.0,
    ) -> LivingFireResult:
        """NMDA-style MAX over basal branches, modulated by top-down apical context & BCM θ_M."""
        if self.stc_tagged and self.stc_expires_at > 0 and time.time() > self.stc_expires_at:
            self.strength = max(0.05, self.strength * 0.3)

        leaked = max(0.0, self.energy - self.leak_rate)

        best_sim = 0.0
        best_idx = -1
        for idx, branch in enumerate(self.basal_branches):
            s = max(0.0, cosine_similarity(basal_vec, branch))
            if s > best_sim:
                best_sim = s
                best_idx = idx

        basal_charge = self._sim_to_charge(best_sim)

        # Apical context gating: amplifies aligned topic, gently dampens off-topic.
        apical_gain = 1.0
        if apical_vec and self.apical_context:
            ctx_sim = cosine_similarity(apical_vec, self.apical_context)
            ctx_charge = self._sim_to_charge(ctx_sim)
            apical_gain = 0.85 + (0.35 * ctx_charge)

        total = max(0.0, min(1.0, leaked + (basal_charge * apical_gain * self.strength) + incoming_signal))
        fired = total >= self.theta_m

        # BCM Sliding Threshold update (homeostatic metaplasticity).
        activity = 1.0 if fired else 0.0
        self.avg_activity = 0.85 * self.avg_activity + 0.15 * activity
        if self.avg_activity > 0.55:
            self.theta_m = round(min(0.80, self.theta_m + 0.015), 4)
        elif self.avg_activity < 0.10:
            self.theta_m = round(max(0.35, self.theta_m - 0.005), 4)

        if fired:
            self.fire_count += 1
            self.last_fired_at = time.time()
            self.energy = 0.15
            # Continuous TTT micro-tuning on the winning branch.
            if best_idx >= 0 and basal_charge >= 0.4:
                self._oja_update_branch(best_idx, basal_vec, lr=0.12)
            return LivingFireResult(
                neuron_id=self.neuron_id,
                fired=True,
                best_branch_idx=best_idx,
                raw_sim=round(best_sim, 4),
                basal_charge=round(basal_charge, 4),
                apical_gain=round(apical_gain, 4),
                final_score=round(total, 4),
                theta_m=self.theta_m,
                memory_output=self.content,
            )

        self.energy = round(total, 4)
        return LivingFireResult(
            neuron_id=self.neuron_id,
            fired=False,
            best_branch_idx=best_idx,
            raw_sim=round(best_sim, 4),
            basal_charge=round(basal_charge, 4),
            apical_gain=round(apical_gain, 4),
            final_score=round(total, 4),
            theta_m=self.theta_m,
            memory_output=None,
        )

    def _oja_update_branch(self, idx: int, vec: List[float], lr: float = 0.2) -> None:
        x = normalize(vec)
        w = self.basal_branches[idx]
        if len(w) != len(x):
            return
        y = max(0.1, cosine_similarity(x, w))
        self.basal_branches[idx] = normalize([wi + lr * y * (xi - y * wi) for wi, xi in zip(w, x)])
        self.rewire_count += 1

    def btsp_capture(
        self,
        basal_vec: List[float],
        fly_hash: Optional[FlyHash] = None,
        apical_vec: Optional[List[float]] = None,
        is_stc_temporary: bool = False,
        ttl_seconds: float = 1800.0,
    ) -> None:
        """BTSP One-Shot Capture: adds a crisp dendritic branch without blurring old ones."""
        x = normalize(basal_vec)
        if not x:
            return
        # Avoid duplicate near-identical branches.
        for idx, b in enumerate(self.basal_branches):
            if cosine_similarity(x, b) >= 0.96:
                self._oja_update_branch(idx, x, lr=0.25)
                break
        else:
            self.basal_branches.append(x)
            self.rewire_count += 1

        if fly_hash is not None:
            self.fly_bits.update(fly_hash.encode(x))
        if apical_vec:
            self.apical_context = normalize(apical_vec)
        if is_stc_temporary:
            self.stc_tagged = True
            self.stc_expires_at = time.time() + ttl_seconds
        else:
            self.stc_tagged = False
            self.stc_expires_at = 0.0

    def rescue_stc(self) -> bool:
        """PRP rescue: converts a temporary STC-tagged weak memory into permanent."""
        if not self.stc_tagged:
            return False
        self.stc_tagged = False
        self.stc_expires_at = 0.0
        self.strength = 1.0
        return True
