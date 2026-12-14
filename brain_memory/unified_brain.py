"""Unified Living Brain: Sensory -> Vectorized L4 <-> L2/3 Neocortex <-> Biophysical Hippocampus + Sleep Replay.

Zero LLMs, zero backpropagation, zero hardcoded rules:
- L4 & L2/3 run on VectorizedHumanCorticalPopulation (Hodgkin-Huxley Cm=0.5, NMDA, ATP/K_ATP, I_M, SK, HCN, AIS).
- L2/3 predicts next cortical state from temporal context and computes ACh surprise on mismatch.
- High-ACh/novel experiences are captured into BiophysicalHippocampalMemory (CA3/CA1 episodic assemblies).
- sleep_replay() replays hippocampal engrams offline into L4/L2/3 without external inputs.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Union
import numpy as np

from .broca_generator import BrocaCorticalGenerator
from .hippocampus import BiophysicalHippocampalMemory
from .sensory_cortex import RawByteDelayReceptorBank
from .vectorized_cortex import VectorizedHumanCorticalPopulation


class UnifiedLivingBrain:
    """Closed-loop living brain uniting Vectorized Cortex (L4 <-> L2/3), Hippocampus, and Offline Sleep."""

    def __init__(
        self,
        input_dim: int = 16384,
        n_l4: int = 128,
        n_l23: int = 64,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.n_l4 = n_l4
        self.n_l23 = n_l23
        self.receptor = RawByteDelayReceptorBank(dim=input_dim)
        self.l4 = VectorizedHumanCorticalPopulation(num_neurons=n_l4, input_dim=input_dim, seed=seed)
        self.l23 = VectorizedHumanCorticalPopulation(num_neurons=n_l23, input_dim=n_l4, seed=seed + 1)
        self.hippocampus = BiophysicalHippocampalMemory(input_dim=input_dim, syn_depression=1.0)
        self.broca = BrocaCorticalGenerator()

        # L2/3 -> L2/3 temporal transition matrix (learned via local STDP/predictive error)
        self.l23_transitions = np.zeros((n_l23, n_l23), dtype=np.float64)
        self._prev_l23: Optional[int] = None
        self._predicted_l23: Optional[int] = None
        self.step_count: int = 0

    def _to_vector(self, sensory_input: Union[str, Sequence[float], np.ndarray]) -> np.ndarray:
        if isinstance(sensory_input, str):
            return np.asarray(self.receptor.encode(sensory_input), dtype=np.float64)
        return np.asarray(sensory_input, dtype=np.float64)

    def step_experience(
        self,
        sensory_input: Union[str, Sequence[float], np.ndarray],
        session_id: str = "live",
        reward: float = 0.0,
        plastic: bool = True,
    ) -> Dict[str, object]:
        """Processes one live sensory experience through L4 -> L2/3 -> Surprise/ACh -> Hippocampus."""
        self.step_count += 1
        x_vec = self._to_vector(sensory_input)

        # 1. Bottom-up L4 sensory feature self-organization
        r_l4 = self.l4.step_population(x_vec, plastic=plastic, lr=0.14)
        l4_code = np.maximum(0.0, self.l4.v_dend - self.l4.v_rest)
        l4_code[r_l4["winner"]] += 4.0

        # 2. L2/3 integration & temporal prediction error (surprise -> ACh)
        r_l23 = self.l23.step_population(l4_code, plastic=plastic, lr=0.16)
        w23 = int(r_l23["winner"])

        surprise = 1.0
        if self._prev_l23 is not None:
            row_sum = float(np.sum(self.l23_transitions[self._prev_l23]))
            if row_sum > 1e-6:
                prob = float(self.l23_transitions[self._prev_l23, w23]) / row_sum
                surprise = max(0.0, 1.0 - prob)
            if plastic:
                # Local STDP transition strengthening + slight reward modulation
                lr_t = 1.0 + max(0.0, reward)
                self.l23_transitions[self._prev_l23] *= 0.92
                self.l23_transitions[self._prev_l23, w23] += lr_t

        # 3. Hippocampal episodic capture & Broca STDP lexical learning on text
        ep_idx = -1
        if isinstance(sensory_input, str):
            if plastic:
                self.broca.observe_text(sensory_input)
            if surprise > 0.35 or reward != 0.0:
                ep_idx = self.hippocampus.absorb_turn(
                    sensory_input,
                    session_id=session_id,
                    turn_idx=self.step_count,
                )

        self._prev_l23 = w23
        pred_next = int(np.argmax(self.l23_transitions[w23])) if float(np.sum(self.l23_transitions[w23])) > 0.0 else w23
        self._predicted_l23 = pred_next

        return {
            "l4_winner": int(r_l4["winner"]),
            "l23_winner": w23,
            "predicted_next_l23": pred_next,
            "surprise": round(surprise, 4),
            "ep_idx": ep_idx,
            "l4_atp": round(float(r_l4["mean_atp"]), 4),
            "l23_atp": round(float(r_l23["mean_atp"]), 4),
        }

    def recall(self, query: str, top_k: int = 5) -> List[Dict[str, object]]:
        """Recalls relevant episodic assemblies from Hippocampus."""
        return self.hippocampus.recall(query, top_k=top_k, use_ca3_hop=True)

    def answer(self, question: str, top_k: int = 3, max_tokens: int = 8) -> Dict[str, object]:
        """Recalls hippocampal engrams and synthesizes an answer via Broca STDP + M-current rollout (0 LLMs)."""
        recs = self.recall(question, top_k=top_k)
        texts = [str(r["text"]) for r in recs]
        gen = self.broca.generate_from_engrams(question, texts, max_tokens=max_tokens)
        return {"answer": gen, "recalled_sessions": [r["session_id"] for r in recs], "top_engram": texts[0] if texts else ""}

    def sleep_replay(self, cycles: int = 2) -> Dict[str, object]:
        """Offline sleep: replays hippocampal episodes into L4/L2/3 and resets AIS fatigue."""
        replayed = 0
        for _ in range(cycles):
            for w_sp in self.hippocampus.sparse_weights:
                vec = np.zeros(self.input_dim, dtype=np.float64)
                for idx, val in w_sp.items():
                    vec[idx] = val
                r_l4 = self.l4.step_population(vec, plastic=True, lr=0.06)
                l4_code = np.maximum(0.0, self.l4.v_dend - self.l4.v_rest)
                l4_code[r_l4["winner"]] += 4.0
                self.l23.step_population(l4_code, plastic=True, lr=0.08)
                replayed += 1
        # Sleep homeostatic reset of AIS fatigue & ATP recovery
        self.l4.ais_offset *= 0.2
        self.l23.ais_offset *= 0.2
        self.l4.atp.fill(1.0)
        self.l23.atp.fill(1.0)
        self._prev_l23 = None
        return {"replayed_engrams": replayed, "l4_atp": 1.0, "l23_atp": 1.0}
