"""
NeuroBrain — ONE Unified Brain Class (with Live Benna-Fusi Continuous Learning).

Rule: ONE single brain. Everything plugs into this class:
  1. Episodic Memory   : Split CA3/CA1 (brain_memory.v10.NeuroEngine)
  2. Neural Cortex     : ENS-4 (v5a, v5b, v5c, v6) — pure NumPy CPU
  3. Token Comparator  : IDF-weighted ColBERT MaxSim (shared v5a space)
  4. Trap Checker Head : Shared PFC head (153 KB, zero duplicate embeddings)
  5. Live Plasticity   : Benna-Fusi (2016) 3-Beaker Conserved-Count Cascade (Problem 27)
"""
import json
import os
import numpy as np

from .cortex import NeuralCortex, tokenize_clean
from .fast_memory import DeltaFastWeights
from .pfc import SharedPFCHead
from .plasticity import BennaFusiPlasticity
from brain_memory.v10.neuro_engine import DEFAULT_STATE_PATH, NeuroEngine

DEFAULT_WEIGHTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


class NeuroBrain:
    """Single unified, continuously learning Neuro brain (offline CPU, zero PyTorch, zero LLM)."""

    def __init__(
        self,
        weights_dir: str = DEFAULT_WEIGHTS_DIR,
        lifetime_state_path: str = DEFAULT_STATE_PATH,
        plastic_mode: bool = True,
    ):
        self.weights_dir = weights_dir
        self.plastic_mode = plastic_mode
        self.cortex = NeuralCortex(weights_dir)
        self.pfc = SharedPFCHead(
            os.path.join(weights_dir, "neuro_pfc_head_v1.npz"),
            shared_column=self.cortex.shared,
        )
        # Load shared lifetime counts ONCE for the 3-beaker Benna-Fusi plasticity cascade
        with open(lifetime_state_path, encoding="utf-8") as f:
            st = json.load(f)
        self._base_df = st["df"]
        self._base_n = st["n_docs"]
        self.plasticity = BennaFusiPlasticity(self._base_df, self._base_n)
        # Problem 30: Surprise-gated 144 KB DeltaFastWeights (residual online meaning memory)
        self.fast_memory = DeltaFastWeights(dim=self.cortex.shared.out_dim)

        # Per-conversation episodic memory (Split CA3/CA1 + cached cortex vectors)
        self._engines = {}
        self._memories = {}      # conv_id -> list[dict]
        self._col_cache = {}     # conv_id -> {col_name: list[np.ndarray]}
        self._col_mats = {}      # conv_id -> {col_name: np.ndarray} (lazy stacked)

    def _make_engine(self) -> NeuroEngine:
        eng = NeuroEngine()
        if self.plastic_mode:
            # Share live plastic importance directly inside Split CA3/CA1 (zero frozen lookup!)
            eng.life_imp = self.plasticity.importance
        return eng

    def _ensure_conv(self, conv_id: str):
        if conv_id not in self._engines:
            self._engines[conv_id] = self._make_engine()
            self._memories[conv_id] = []
            self._col_cache[conv_id] = {c.name: [] for c in self.cortex.columns}
            self._col_mats[conv_id] = None

    def clear(self, conv_id: str = "default"):
        for store in (self._engines, self._memories, self._col_cache, self._col_mats):
            store.pop(conv_id, None)

    def learn(
        self,
        text: str,
        speaker: str = "",
        date_time: str = "",
        raw_context: str = "",
        dia_ids=None,
        conv_id: str = "default",
    ) -> bool:
        """
        Store one memory into BOTH Split CA3/CA1 and the shared Neural Cortex,
        AND update the live 3-beaker Benna-Fusi plasticity cascade (Problem 27).
        """
        self._ensure_conv(conv_id)
        added = self._engines[conv_id].ingest_packet(
            text,
            speaker=speaker,
            date_time=date_time,
            raw_context=raw_context,
            dia_ids=dia_ids,
            conv_id=conv_id,
        )
        if not added:
            return False

        prefix = " ".join(([f"[{date_time}]"] if date_time else []) + ([f"{speaker}:"] if speaker else []))
        obs_txt = (prefix + " " + text.strip()).strip()
        if self.plastic_mode:
            self.plasticity.observe_document(set(tokenize_clean(obs_txt)), context_id=conv_id)

        self._memories[conv_id].append({
            "text": obs_txt,
            "speaker": speaker,
            "date_time": date_time,
            "dia_ids": list(dia_ids or []),
        })
        embs = self.cortex.encode_all(obs_txt)
        for col_name, vec in embs.items():
            self._col_cache[conv_id][col_name].append(vec)
        self._col_mats[conv_id] = None
        return True

    def sleep(self):
        """Run SWR idle consolidation: relax transient u1 noise, keep slow u3 protected."""
        self.plasticity.sleep()

    def save_plasticity(self, path: str):
        """Persist learned continuous-learning state across restarts."""
        self.plasticity.save(path)

    def load_plasticity(self, path: str) -> bool:
        """Restore learned continuous-learning state."""
        return self.plasticity.load(path)

    def teach_meaning(self, cue_text: str, target_text: str, reward: float = 1.0) -> dict:
        """
        Problem 30: Surprise-gated live Delta Rule meaning update (<0.1 ms CPU).
        Teaches the 144 KB fast-weight matrix that `cue_text` should recall `target_text`
        WITHOUT modifying the frozen Universal Base embeddings.
        """
        k = self.cortex.shared.encode(cue_text)
        v = self.cortex.shared.encode(target_text)
        return self.fast_memory.learn_pair(k, v, reward=reward)

    def meaning_similarity(self, query_text: str, memory_text: str) -> float:
        """Cosine similarity in shared v5a space WITH live DeltaFastWeights bridge applied."""
        q = self.fast_memory.apply(self.cortex.shared.encode(query_text))
        m = self.cortex.shared.encode(memory_text)
        return float(np.dot(q, m))

    def save_fast_memory(self, path: str):
        self.fast_memory.save(path)

    def load_fast_memory(self, path: str) -> bool:
        return self.fast_memory.load(path)

    def word_importance(self, word: str) -> float:
        """Inspect live learned word importance (including newly learned domain words)."""
        return self.plasticity.habit_importance(word.lower())

    def _get_mats(self, conv_id: str):
        if self._col_mats[conv_id] is None:
            self._col_mats[conv_id] = {
                name: np.stack(vecs, axis=0)
                for name, vecs in self._col_cache[conv_id].items()
            }
        return self._col_mats[conv_id]

    def recall(
        self,
        query: str,
        conv_id: str = "default",
        top_k: int = 5,
        thresh: float = 0.65,
        mode: str = "unified",
    ):
        """
        Recall from the ONE unified Neuro brain.

        mode:
          - "unified" : Split CA3/CA1 (live plastic imp) + ENS-4 CA3 + ColBERT MaxSim + Shared PFC
          - "neural"  : Pure neural ENS-4 CA3 + ColBERT MaxSim (zero 0.5.0 rules)
        """
        if conv_id not in self._memories or not self._memories[conv_id]:
            return None, [], 0.0, {"ca3": 0.0, "maxsim": 0.0, "pfc": 0.0, "ca1": 0.0}

        mems = self._memories[conv_id]
        q_embs = self.cortex.encode_all(query)
        mats = self._get_mats(conv_id)
        sims = self.cortex.similarity_matrix(q_embs, mats)
        n_top_idx = np.argsort(-sims)[:top_k]
        bi = int(n_top_idx[0])

        ca3_score = float(sims[bi])
        mx_score = self.cortex.maxsim(query, mems[bi]["text"])
        pfc_score = self.pfc.score_pair(query, mems[bi]["text"])

        if mode == "neural":
            conf = 0.5 * ca3_score + 0.5 * mx_score
            top_p = [mems[int(i)] for i in n_top_idx]
            signals = {"ca3": ca3_score, "maxsim": mx_score, "pfc": pfc_score, "ca1": 0.0}
            return (top_p[0]["text"] if conf >= thresh else None), top_p, conf, signals

        _, base_top, ca1_conf = self._engines[conv_id].recall(
            query, conv_id=conv_id, top_k=max(top_k, 10), thresh=0.0
        )
        conf = 0.65 * ca1_conf + 0.15 * ca3_score + 0.15 * mx_score + 0.05 * pfc_score
        signals = {"ca3": ca3_score, "maxsim": mx_score, "pfc": pfc_score, "ca1": float(ca1_conf)}
        top_p = (base_top[:top_k] if base_top else [mems[int(i)] for i in n_top_idx])
        best_ans = top_p[0]["text"] if (top_p and conf >= thresh) else None
        return best_ans, top_p, float(conf), signals
