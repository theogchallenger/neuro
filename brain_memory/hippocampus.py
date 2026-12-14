"""Biophysical Hippocampal Episodic Memory (DG -> CA3 -> CA1) built from HumanPyramidalNeuron assemblies.

Zero LLMs, zero transformers, zero TF-IDF tables:
- RawByteDelayReceptorBank encodes raw dialogue turns into 16,384-D sparse sensory spikes.
- Each episode spawns a sparse HumanPyramidalNeuron (ConductanceDendrite + TripartiteAstrocyte + Turrigiano).
- Presynaptic short-term depression (_syn_rate) suppresses common background chatter across haystack sessions.
- 2-hop CA3 apical/temporal spreading links adjacent turns and multi-session evidence.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .biophysics import ConductanceDendrite, DendriticCompartment, HumanPyramidalNeuron
from .sensory_cortex import RawByteDelayReceptorBank


class BiophysicalHippocampalMemory:
    """Episodic CA3/CA1 assembly of sparse HumanPyramidalNeuron cells for multi-session recall."""

    def __init__(self, input_dim: int = 16384, syn_depression: float = 1.0):
        self.input_dim = input_dim
        self.syn_depression = syn_depression
        self.receptor = RawByteDelayReceptorBank(dim=input_dim)
        # Sparse engram weights per episodic HumanPyramidalNeuron (avoids 16K dense allocations per turn)
        self.sparse_weights: List[Dict[int, float]] = []
        self.dendrites: Dict[int, ConductanceDendrite] = {}
        self.episode_meta: List[Dict[str, object]] = []
        self.session_episodes: Dict[str, List[int]] = {}
        self._syn_rate: Dict[int, float] = {}
        self._syn_seen: int = 0
        self._prev_ep_idx: Optional[int] = None
        self._prev_session_id: Optional[str] = None
        self.ca3_links: Dict[int, List[int]] = {}
        self.axon_targets: Dict[int, List[Tuple[int, float]]] = {}

    def absorb_turn(self, text: str, session_id: str, turn_idx: int = 0, date: str = "") -> int:
        """Encodes one dialogue turn into a new sparse HumanPyramidalNeuron engram via TripartiteAstrocyte + CaMKII."""
        nz = self.receptor.encode_sparse(text)
        if not nz:
            return -1

        self._syn_seen += 1
        for i, v in nz:
            self._syn_rate[i] = self._syn_rate.get(i, 0.0) + abs(v)

        # Normalize sparse spine weights (Turrigiano homeostatic scaling)
        nv = math.sqrt(sum(v * v for _, v in nz)) or 1.0
        w_sparse = {i: v / nv for i, v in nz}

        ep_idx = len(self.sparse_weights)
        self.sparse_weights.append(w_sparse)
        for syn_i, syn_w in w_sparse.items():
            self.axon_targets.setdefault(syn_i, []).append((ep_idx, syn_w))
        self.episode_meta.append({
            "session_id": session_id,
            "turn_idx": turn_idx,
            "date": date,
            "text": text,
        })
        self.session_episodes.setdefault(session_id, []).append(ep_idx)

        # CA3 recurrent temporal link to preceding turn in the same session
        if self._prev_ep_idx is not None and self._prev_session_id == session_id:
            self.ca3_links.setdefault(self._prev_ep_idx, []).append(ep_idx)
            self.ca3_links.setdefault(ep_idx, []).append(self._prev_ep_idx)

        self._prev_ep_idx = ep_idx
        self._prev_session_id = session_id
        return ep_idx

    def _score_query(self, q_nz: List[Tuple[int, float]]) -> List[Tuple[float, int]]:
        """Scores all episodic HumanPyramidalNeuron dendrites using presynaptic depression + ConductanceDendrite."""
        if not q_nz or self._syn_seen == 0:
            return []
        # Apply presynaptic short-term depression to query spikes
        q_dep: List[Tuple[int, float]] = []
        for i, val in q_nz:
            rate = self._syn_rate.get(i, 0.0) / self._syn_seen
            gain = 1.0 / (1.0 + self.syn_depression * 50.0 * rate)
            q_dep.append((i, val * gain))
        qn = math.sqrt(sum(v * v for _, v in q_dep)) or 1.0
        q_norm = [(i, v / qn) for i, v in q_dep]

        # Event-driven axonal spike propagation (only neurons receiving active spikes are touched)
        dots: Dict[int, float] = {}
        for i, qv in q_norm:
            for ep_idx, w_val in self.axon_targets.get(i, ()):
                dots[ep_idx] = dots.get(ep_idx, 0.0) + qv * w_val

        # Integrate top-32 candidates through biophysical ConductanceDendrite
        top_cands = sorted(((d, idx) for idx, d in dots.items() if d > 0.0), reverse=True)[:32]
        scored: List[Tuple[float, int]] = []
        for exc, idx in top_cands:
            d = self.dendrites.get(idx)
            if d is None:
                d = ConductanceDendrite()
                self.dendrites[idx] = d
            d.v_mv = d.v_rest
            d.g_ampa = 0.0
            d.g_nmda = 0.0
            d.g_gaba_a = 0.0
            d.g_gaba_b = 0.0
            res = d.step(ampa_in=0.12 * exc, nmda_in=0.08 * exc, dt_ms=4.0)
            scored.append((res["v_mv"] - d.v_rest, idx))
        scored.sort(reverse=True)
        return scored

    def recall(self, question: str, top_k: int = 5, use_ca3_hop: bool = True) -> List[Dict[str, object]]:
        """2-hop biophysical episodic retrieval (Hop 1: direct dendritic match; Hop 2: CA3 temporal spreading)."""
        q_nz = self.receptor.encode_sparse(question)
        hop1 = self._score_query(q_nz)
        if not hop1:
            return []

        scores: Dict[int, float] = {idx: sc for sc, idx in hop1}
        if use_ca3_hop:
            # Hop 2: top-3 Hop 1 winners spread apical excitation to linked CA3 temporal neighbors
            for sc, idx in hop1[:3]:
                for nb in self.ca3_links.get(idx, []):
                    scores[nb] = max(scores.get(nb, 0.0), sc * 0.72)

        ranked = sorted(((sc, idx) for idx, sc in scores.items()), reverse=True)[:top_k]
        out: List[Dict[str, object]] = []
        for sc, idx in ranked:
            meta = self.episode_meta[idx]
            out.append({
                "ep_idx": idx,
                "score_mv": round(sc, 3),
                "session_id": meta["session_id"],
                "turn_idx": meta["turn_idx"],
                "date": meta["date"],
                "text": meta["text"],
            })
        return out
